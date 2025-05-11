import sys
sys.path.append('.')
sys.path.append('..')

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from torchvision.utils import save_image
from torch.utils.data import DataLoader

import os
import argparse
from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.llama import Llama_models
from autoregressive.models.generate import generate
from autoregressive.models.io_model import IOModel
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image
import numpy as np
from dataset.dataset_val import build_validation_dataset
from tqdm import tqdm
import math
import cv2
from dataset.dataset_utils import show_mask, visualize_images, denormalize, calculate_iou, calculate_resize_factor_and_put_zeros

def agerage_hausdorff_distance(pred, gt):
    def distance(a, b):
        return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)
    
    # 计算h(pred, gt)
    h_pred_gt = []
    for a in pred:
        min_dist = float('inf')
        for b in gt:
            d = distance(a, b)
            if d < min_dist:
                min_dist = d
        h_pred_gt.append(min_dist)
    if len(h_pred_gt) == 0:
        return 0
    mean_h_pred_gt = sum(h_pred_gt) *1.0 / len(h_pred_gt)
    
    # 计算h(gt, pred)
    h_gt_pred = []
    for b in gt:
        min_dist = float('inf')
        for a in pred:
            d = distance(b, a)
            if d < min_dist:
                min_dist = d
        h_gt_pred.append(min_dist)
    if len(h_gt_pred) == 0:
        return 0
    mean_h_gt_pred = sum(h_gt_pred) *1.0 / len(h_gt_pred)
    
    return (mean_h_pred_gt + mean_h_gt_pred) / 2


def compute_AHD(gen_mask, gt_mask, iou):
    edges_A = cv2.Canny((gen_mask*255).astype(np.uint8), 100, 200)
    edges_B = cv2.Canny((gt_mask*255).astype(np.uint8), 100, 200)
    edge_coordinates_A = np.argwhere(edges_A == 255)
    edge_coordinates_B = np.argwhere(edges_B == 255)
    hd_score = agerage_hausdorff_distance(edge_coordinates_A, edge_coordinates_B)
    thresholds = []
    if iou >= 0.5:
        thresholds.append('0.5')
    if iou >= 0.6:
        thresholds.append('0.6')
    if iou >= 0.7:
        thresholds.append('0.7')
    if iou >= 0.8:
        thresholds.append('0.8')
    if iou >= 0.9:
        thresholds.append('0.9')
    return hd_score, thresholds


def main(args):
    # Setup PyTorch:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]

    IO_model = IOModel(args, device, precision)

    # create and load llama model
    latent_size = args.image_size // args.downsample_size
    code_len = latent_size ** 2
    # assert code_len == args.image_token_num
    llama_model = Llama_models[args.llama_model](
        model_type=args.llama_type,
        vocab_size=args.codebook_size,

        text_token_num=args.text_token_num,
        text_feature_dim=args.text_feature_dim,

        image_token_num=code_len,
        image_patch_size=args.image_patch_size,
        image_feature_dim=args.image_feature_dim,
    ).to(device=device, dtype=precision)

    print(args.llama_ckpt)
    checkpoint = torch.load(args.llama_ckpt, map_location="cpu", weights_only=False)
    if "model" in checkpoint:  # ddp
        model_weight = checkpoint["model"]
    elif "module" in checkpoint: # deepspeed
        model_weight = checkpoint["module"]
    elif "state_dict" in checkpoint:
        model_weight = checkpoint["state_dict"]
    else:
        raise Exception("please check model weight")

    llama_model.load_state_dict(model_weight, strict=True)
    llama_model.eval()
    del checkpoint
    print(f"llama model is loaded")

    # if args.compile:
    #     print(f"compiling the model...")
    #     llama_model = torch.compile(
    #         llama_model,
    #         mode="reduce-overhead",
    #         fullgraph=True
    #     ) # requires PyTorch 2.0 (optional)
    # else:
    #     print(f"no need to compile model in evaluation") 

    dataset = build_validation_dataset(args)

    # 语义分割按数据集、按类别保存
    iou_score_for_each_semantic_dataset = {dataset_names: {} for dataset_names in args.selected_dataset.split('|')}
    same_token_num_for_each_semantic_dataset = {dataset_names: {} for dataset_names in args.selected_dataset.split('|')}

    # referring分割按类别保存
    iou_score_for_each_ref_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}
    same_token_num_for_each_ref_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}

    # 平均豪斯多夫距离，仅保存ade20k和refcoco_val数据集
    mean_AHD_results = {
        "ade20k": {"0.5": [], "0.6": [], "0.7": [], "0.8": [], "0.9": []},
        "refcoco_val": {"0.5": [], "0.6": [], "0.7": [], "0.8": [], "0.9": []},
    }

    for dataset_names in args.selected_dataset.split('|'):
        mask_image_path = os.path.join(args.output_dir, dataset_names)
        if os.path.exists(mask_image_path):
            os.system(f"rm -r {mask_image_path}")
        os.makedirs(mask_image_path, exist_ok=True)
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    )

    num = 0
    with torch.no_grad():
        for output_masks, input_images, texts, valid, binary_gt_masks, original_shapes, dataset_names, object_names, image_basenames in tqdm(loader):
            # if dataset_names[0] in same_token_num_for_each_ref_dataset and same_token_num_for_each_ref_dataset[dataset_names[0]] != []:
            #     continue
            # if dataset_names[0] in same_token_num_for_each_semantic_dataset and same_token_num_for_each_semantic_dataset[dataset_names[0]] != {}:
            #     continue
            bs = output_masks.shape[0]
            # binary_gt_masks = binary_gt_masks.to(device, non_blocking=True)
            output_masks_codes, input_image_feature, input_text_feature, attn_masks = IO_model(
                output_masks=output_masks,
                input_images=input_images,
                texts=texts,
                valid=valid,
                training=False
            )

            # print('-------------------------val-------------------------')
            # print('input_image_feature', input_image_feature.shape)
            # print('input_text_feature', input_text_feature.shape)
            # print('attn_masks', attn_masks.shape)    
            # print('output_masks_codes', output_masks_codes.shape)    
            # print('original_shapes', original_shapes.shape, original_shapes)    
            # print('-------------------------val-------------------------')

            # 生成code
            code_generate, _ = generate(
                llama_model, input_image_feature, input_text_feature, attn_masks, 
                code_len, args.codebook_size, "greedy"
                )
            # print("code_generate", code_generate)

            same_token_nums = (code_generate.reshape(bs, -1) == output_masks_codes).sum(dim=-1).cpu().tolist()

            # 生成masks并二值化
            masks_generate = IO_model.vq_model.decode_code(code_generate, [bs, args.codebook_embed_dim, latent_size, latent_size]).cpu() # output value is between [-1, 1]

            # 保存结果
            for i in range(bs):
                binary_masks_generate = (masks_generate[i][0] > 0).float()
                # current_mask = calculate_resize_factor_and_put_zeros(binary_masks_generate, original_shapes[i])
                intersection, union, fp, fn = calculate_iou(binary_masks_generate, binary_gt_masks[i], return_both=True)
                iou_scores = intersection / union
                
                if 'ref' in dataset_names[i]:
                    iou_score_for_each_ref_dataset[dataset_names[i]].append({
                        "intersection": intersection,
                        "union": union
                    })
                    same_token_num_for_each_ref_dataset[dataset_names[i]].append(same_token_nums[i])
                else:
                    if object_names[i] not in iou_score_for_each_semantic_dataset[dataset_names[i]]:
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]] = {
                            'intersection': [intersection],
                            'fp': [fp],
                            'fn': [fn],
                        }
                        same_token_num_for_each_semantic_dataset[dataset_names[i]][object_names[i]] = [same_token_nums[i]]
                    else:
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['intersection'].append(intersection)
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['fp'].append(fp)
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['fn'].append(fn)
                        same_token_num_for_each_semantic_dataset[dataset_names[i]][object_names[i]].append(same_token_nums[i])

                if iou_scores >= 0.5 and dataset_names[i] in ['ade20k', 'refcoco_val']:
                    hd_score, thresholds = compute_AHD(binary_masks_generate.cpu().numpy(), binary_gt_masks[i].cpu().numpy(), iou_scores)
                    for threshold in thresholds:
                        mean_AHD_results[dataset_names[i]][threshold].append(hd_score)

                # 输出一部分可视化图片
                if i == 0:
                    mask_name = f"{intersection/union:.2f}_{image_basenames[i]}_{texts[i].replace('/', '').replace(' ', '_')[:100]}.png"
                    input_image_np = ((input_images[i]).cpu().numpy()).astype(np.uint8)
                    # re_input_image = Image.fromarray(input_image_np)
                    mask = masks_generate[i]
                    gen_output_mask_np = (denormalize(mask).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                    re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                    stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                    output_mask_np_o = ((binary_gt_masks[i]).unsqueeze(-1).repeat(1, 1, 3).cpu().numpy() * 255).astype(np.uint8)
                    re_gt_output_mask = Image.fromarray(output_mask_np_o)
                    stacked_image = show_mask(input_image_np, output_mask_np_o)
                    visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, 
                                    texts[i], os.path.join(args.output_dir, dataset_names[i]), mask_name)


            #     num += 1
            # if num > 1:
            #     break


    # print('iou_counts_for_each_datasets', iou_counts_for_each_datasets)
    llama_ckpt_name = os.path.basename(args.llama_ckpt)

    if 'ref' in args.selected_dataset:
        with open(f"{args.output_dir}/{llama_ckpt_name}_referring_eval_info.txt", "w") as eval_f:
            eval_f.write(f"dataset          num       cIoU      gIoU      Max IoU     Min IoU     Max Same Token Num   Min Same Token Num   Average Same Token Num\n")
            for dataset_name, eval_results in iou_score_for_each_ref_dataset.items():
                if eval_results == [] or dataset_name in ['ade20k', 'cocostuff', 'cityscapes', 'ade847', 'pc459', 'pc59', 'voc']:
                    continue
                # 计算cIoU: 所有结果的累计IoU
                sum_intersection = sum([o["intersection"] for o in eval_results])
                sum_union = sum([o["union"] for o in eval_results])
                ciou = sum_intersection / sum_union

                iou = [o["intersection"]/o["union"] for o in eval_results]
                max_iou = max(iou)
                min_iou = min(iou)
                # 计算gIoU: 所有结果的平均IoU
                giou = sum(iou) / len(iou)
                
                same_token_nums = same_token_num_for_each_ref_dataset[dataset_name]
                max_same_token_num = max(same_token_nums)
                min_same_token_num = min(same_token_nums)
                avg_same_token_num = sum(same_token_nums) / len(iou)

                eval_f.write(f"{dataset_name:<17}")
                eval_f.write(f"{len(iou):<10}")
                eval_f.write(f"{ciou:.5f}".ljust(10))
                eval_f.write(f"{giou:.5f}".ljust(10))
                eval_f.write(f"{max_iou:.5f}".ljust(12))
                eval_f.write(f"{min_iou:.5f}".ljust(12))
                eval_f.write(f"{max_same_token_num:.0f}".ljust(3)+" / "+f"{(max_same_token_num/code_len):.2f}".ljust(15))
                eval_f.write(f"{min_same_token_num:.0f}".ljust(3)+" / "+f"{(min_same_token_num/code_len):.2f}".ljust(15))
                eval_f.write(f"{avg_same_token_num:.0f}".ljust(3)+" / "+f"{(avg_same_token_num/code_len):.2f}\n")
            
            eval_f.write(f"\nrefcoco_val mean hausdorff distance: \n")
            for iou, ahd_res in mean_AHD_results['refcoco_val'].items():
                eval_f.write(f"IoU: {iou}, num: {len(ahd_res)}, mean AHD: {round(sum(ahd_res)/len(ahd_res), 6) if len(ahd_res) > 0 else 0}\n")


    # semantic
    for dataset_name, eval_results in iou_score_for_each_semantic_dataset.items():
        if 'ref' in dataset_name:
            continue
        with open(f"{args.output_dir}/{llama_ckpt_name}_{dataset_name}_eval_info.txt", "w") as eval_f:
            total_eval_count = sum(len(scores['fp']) for scores in eval_results.values())
            eval_f.write(f"验证集图片数量: {total_eval_count}\n")

            each_category_scores = [sum(scores['intersection']) / (sum(scores['intersection']) + sum(scores['fp']) + sum(scores['fn'])) for scores in eval_results.values()]
            if len(each_category_scores) == 0:
                continue
            avg_scores = sum(each_category_scores) / len(each_category_scores)
            eval_f.write(f"mIoU: {avg_scores:.4f}\n")

            if dataset_name == 'ade20k':
                eval_f.write(f"\nmean hausdorff distance: \n")
                for iou, ahd_res in mean_AHD_results[dataset_name].items():
                    eval_f.write(f"IoU: {iou}, num: {len(ahd_res)}, mean AHD: {round(sum(ahd_res)/len(ahd_res), 6) if len(ahd_res) > 0 else 0}\n")

            sorted_categories = sorted(eval_results.items(), key=lambda x: sum(x[1]['intersection']) / (sum(x[1]['intersection'])+sum(x[1]['fp'])+sum(x[1]['fn'])), reverse=True)
            eval_f.write("\n各个类别验证结果:\n")
            eval_f.write(f"Class                 Count      Average score     Max Same Token Num   Min Same Token Num   Average Same Token Num\n")
            for category, scores in sorted_categories:
                count = len(scores['fp'])
                if count == 0:
                    continue
                avg_score = sum(scores['intersection']) / sum(scores['intersection']+scores['fp']+scores['fn'])

                same_token_nums = same_token_num_for_each_semantic_dataset[dataset_name][category]
                max_same_token_num = max(same_token_nums)
                min_same_token_num = min(same_token_nums)
                avg_same_token_num = sum(same_token_nums) / count
                eval_f.write(f"{category:<21} {count:<10} ")
                eval_f.write(f"{avg_score:.5f}".ljust(18))
                eval_f.write(f"{max_same_token_num:.0f}".ljust(3)+" / "+f"{(max_same_token_num/code_len):.2f}".ljust(15))
                eval_f.write(f"{min_same_token_num:.0f}".ljust(3)+" / "+f"{(min_same_token_num/code_len):.2f}".ljust(15))
                eval_f.write(f"{avg_same_token_num:.0f}".ljust(3)+" / "+f"{(avg_same_token_num/code_len):.2f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # train data
    parser.add_argument("--val_data_path", type=str, default='')
    parser.add_argument("--selected_dataset", type=str, default='ade20k')
    parser.add_argument("--resize_or_pad", type=str, choices=['resize', 'pad'], default='resize')
    # CLIP model
    parser.add_argument("--image_patch_size", type=int, choices=[14, 16], default=16)
    parser.add_argument("--clip_model_name", type=str, default='SigLIP')
    parser.add_argument("--clip_model_path", type=str, default='google/siglip2-large-patch16-256')
    parser.add_argument("--image_feature_dim", type=int, default=1024)
    parser.add_argument("--text_feature_dim", type=int, default=1024)
    parser.add_argument("--text_token_num", type=int, default=80, help="max token number of text input")
    # VQVAE model
    parser.add_argument("--vq_model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq_ckpt", type=str, default="vq_ds16_t2i.pt", help="ckpt path for vq model")
    parser.add_argument("--codebook_size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook_embed_dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image_size", type=int, choices=[224, 256, 384, 512], default=256)
    parser.add_argument("--downsample_size", type=int, choices=[8, 14, 16], default=16)
    # llama model
    # parser.add_argument("--vocab_size", type=int, default=16384, help="vocabulary size of visual tokenizer")
    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="llama_H")
    parser.add_argument("--llama_ckpt", type=str, default=None, help="ckpt path for resume training")
    parser.add_argument("--llama_type", type=str, choices=['pretrain', 'sft'], default="pretrain")
    # other
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--precision", type=str, default='bf16', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--output_dir", type=str, default='./eval')
    # parser.add_argument("--output_visualization_results", type=bool, default='False')
    args = parser.parse_args()
    main(args)
