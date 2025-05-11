import sys
sys.path.append('.')
sys.path.append('..')
import os
import random
import numpy as np
import torch
import argparse
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader
from model.janus.models import MultiModalityCausalLM, VLChatProcessor
from model.seg_processor import SegProcessor
# from model.janus.models.processing_vlm import BatchedVLChatProcessorOutput
from dataset.dataset_val import build_val_dataset
from model.janus.utils.io import load_pil_images
from PIL import Image
from tqdm import tqdm
import math
import cv2
from dataset.dataset_utils import calculate_resize_factor_and_put_zeros, calculate_iou, denormalize, show_mask, visualize_images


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


@torch.inference_mode()
def generate(
    model: MultiModalityCausalLM,
    processor: SegProcessor,
    prepare_inputs: dict,
    temperature: float = 1,
    image_token_num_per_image: int = 576,
    img_size: int = 384,
    patch_size: int = 16,
    device: str = 'cuda:0'
):
    batch_size = prepare_inputs['input_ids'].shape[0]

    inputs_embeds = model.prepare_inputs_embeds(**prepare_inputs)
    # print('inputs_embeds', inputs_embeds.shape)

    generated_tokens = torch.zeros((batch_size, image_token_num_per_image,), dtype=torch.int).to(device)
    attention_mask = prepare_inputs['attention_mask']

    for i in range(image_token_num_per_image):
        outputs = model.language_model.model(
            inputs_embeds=inputs_embeds, 
            attention_mask=attention_mask,
            use_cache=True, 
            past_key_values=outputs.past_key_values if i != 0 else None)
        hidden_states = outputs.last_hidden_state
        # print('outputs', outputs.keys())
        # print('outputs.last_hidden_state', outputs.last_hidden_state)
        
        logits = model.gen_head(hidden_states[:, -1, :])
        probs = torch.softmax(logits / temperature, dim=-1)
        # print(i)
        # print('probs', probs.shape)

        next_token = torch.multinomial(probs, num_samples=1)
        # _, next_token = torch.topk(probs, k=1, dim=-1)
        # print('next_token', next_token.shape, next_token)
        generated_tokens[:, i] = next_token.squeeze(dim=-1)
        # print('generated_tokens', generated_tokens.shape)

        img_embeds = model.prepare_gen_img_embeds(next_token)
        # print('img_embeds', img_embeds.shape)
        inputs_embeds = img_embeds
        # print('inputs_embeds_next', inputs_embeds.shape)

        attention_mask = torch.cat([attention_mask, torch.ones((batch_size, 1), device=device)], dim=1)

    # print('generated_tokens', generated_tokens.shape, generated_tokens)
    masks = model.gen_vision_model.decode_code(generated_tokens.to(dtype=torch.int), shape=[batch_size, 8, img_size//patch_size, img_size//patch_size])

    return masks.float().cpu(), generated_tokens


def main(args):
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    device = 'cuda:0'
    precision = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    model = MultiModalityCausalLM.from_pretrained(args.base_model_path)
    processor = SegProcessor.from_pretrained(args.base_model_path)
    code_len = 576
    lora_config = LoraConfig.from_pretrained(args.lora_model_path)
    model = get_peft_model(model, lora_config)
    checkpoint = torch.load(os.path.join(args.lora_model_path, "checkpoint.pt"), map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.merge_and_unload()
    model = model.to(precision).to(device)
    model.eval()

    dataset = build_val_dataset(args)
    print('val data:', len(dataset))

    # 语义分割按数据集、按类别保存
    iou_score_for_each_semantic_dataset = {dataset_names: {} for dataset_names in args.selected_dataset.split('|')}
    same_token_num_for_each_semantic_dataset = {dataset_names: {} for dataset_names in args.selected_dataset.split('|')}
    
    # referring分割按类别保存
    iou_score_for_each_ref_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}
    same_token_num_for_each_ref_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}
    
    # reasoning分割按类别保存
    iou_score_for_each_reason_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}
    same_token_num_for_each_reason_dataset = {dataset_names: [] for dataset_names in args.selected_dataset.split('|')}
    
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
        for seg_batch in tqdm(loader):
            batch_size = seg_batch['input_ids'].shape[0]
            # print(batch_size, seg_batch['input_ids'])
            input_images = (denormalize(seg_batch['pixel_values'].squeeze(1)).numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
            seg_batch['input_ids'] = seg_batch['input_ids'].to(device) 
            seg_batch['attention_mask'] = seg_batch['attention_mask'].to(device)
            seg_batch['images_seq_mask'] = seg_batch['images_seq_mask'].to(device)
            seg_batch['images_emb_mask'] = seg_batch['images_emb_mask'].to(device)
            seg_batch['pixel_values'] = seg_batch['pixel_values'].to(precision).to(device)
            output_mask_image = seg_batch.pop('output_mask_image').to(precision).to(device)
            binary_gt_mask = seg_batch.pop('binary_gt_mask')
            binary_gt_mask_numpy = binary_gt_mask.cpu().numpy()
            object_names = seg_batch.pop('object_names')
            texts = seg_batch.pop('texts')
            dataset_names = seg_batch.pop('dataset_names')
            image_basenames = seg_batch.pop('image_basenames')

            # if dataset_names[0] in same_token_num_for_each_ref_dataset and same_token_num_for_each_ref_dataset[dataset_names[0]] != []:
            #     continue
            # if dataset_names[0] in same_token_num_for_each_semantic_dataset and same_token_num_for_each_semantic_dataset[dataset_names[0]] != {}:
            #     continue

            with torch.no_grad():
                _, _, [_, _, output_mask_ids] = model.gen_vision_model.encode(output_mask_image)
                output_mask_ids = output_mask_ids.reshape(batch_size, -1)

            output_masks, generated_tokens = generate(
                model=model,
                processor=processor,
                prepare_inputs=seg_batch,
                device=device,
            )
            # print("code_generate", code_generate)

            same_token_nums = (generated_tokens.reshape(batch_size, -1) == output_mask_ids).sum(dim=-1).cpu().tolist()
            binary_masks_generate = (output_masks[:, 0] > 0)
            binary_masks_generate_numpy = binary_masks_generate.cpu().numpy()
            # current_mask = calculate_resize_factor_and_put_zeros(binary_masks_generate, original_shapes[i])
            intersection, union, fp, fn = calculate_iou(binary_masks_generate, binary_gt_mask, return_both=True)
            iou_scores = [intersection[i] / union[i] for i in range(batch_size)]

            visual_masks = np.zeros((batch_size, 384, 384, 3), dtype=np.uint8)
            visual_masks[:, :, :] = np.clip((output_masks.numpy().transpose(0, 2, 3, 1) + 1) / 2 * 255, 0, 255)
            gt_mask_image = (binary_gt_mask.unsqueeze(-1).expand(-1, -1, -1, 3).cpu().numpy() * 255).astype(np.uint8)
            
            # 保存结果
            for i in range(batch_size):
                if 'ref' in dataset_names[i]:
                    iou_score_for_each_ref_dataset[dataset_names[i]].append({
                        "intersection": intersection[i],
                        "union": union[i]
                    })
                    same_token_num_for_each_ref_dataset[dataset_names[i]].append(same_token_nums[i])
                elif 'reason' in dataset_names[i]:
                    iou_score_for_each_reason_dataset[dataset_names[i]].append({
                        "intersection": intersection[i],
                        "union": union[i]
                    })
                    same_token_num_for_each_reason_dataset[dataset_names[i]].append(same_token_nums[i])
                else:
                    if object_names[i] not in iou_score_for_each_semantic_dataset[dataset_names[i]]:
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]] = {
                            'intersection': [intersection[i]],
                            'fp': [fp[i]],
                            'fn': [fn[i]],
                        }
                        same_token_num_for_each_semantic_dataset[dataset_names[i]][object_names[i]] = [same_token_nums[i]]
                    else:
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['intersection'].append(intersection[i])
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['fp'].append(fp[i])
                        iou_score_for_each_semantic_dataset[dataset_names[i]][object_names[i]]['fn'].append(fn[i])
                        same_token_num_for_each_semantic_dataset[dataset_names[i]][object_names[i]].append(same_token_nums[i])

                if iou_scores[i] >= 0.5 and dataset_names[i] in ['ade20k', 'refcoco_val']:
                    hd_score, thresholds = compute_AHD(binary_masks_generate_numpy[i], binary_gt_mask_numpy[i], iou_scores[i])
                    for threshold in thresholds:
                        mean_AHD_results[dataset_names[i]][threshold].append(hd_score)


                # 输出一部分可视化图片
                if i == 0:
                    mask_name = f"{intersection[i]/union[i]:.2f}_{image_basenames[i]}_{texts[i].replace('/', '').replace(' ', '_')[:100]}.png"
                    input_image_np = input_images[i]
                    # re_input_image = Image.fromarray(input_image_np)
                    gen_output_mask_np = visual_masks[i]
                    re_gen_output_mask = Image.fromarray(gen_output_mask_np)
                    stacked_gen_image = show_mask(input_image_np, gen_output_mask_np)
                    output_mask_np_o = gt_mask_image[i]
                    re_gt_output_mask = Image.fromarray(output_mask_np_o)
                    stacked_image = show_mask(input_image_np, output_mask_np_o)
                    visualize_images(input_image_np, re_gt_output_mask, stacked_image, re_gen_output_mask, stacked_gen_image, 
                                    texts[i], os.path.join(args.output_dir, dataset_names[i]), mask_name)

            # torch.cuda.empty_cache()
            # num += 1
            # if num > 2:
            #     break


    ckpt_name = os.path.basename(args.lora_model_path)

    if 'reason' in args.selected_dataset:
        with open(f"{args.output_dir}/{ckpt_name}_reasoning_eval_info.txt", "w") as eval_f:
            eval_f.write(f"dataset          num       cIoU      gIoU      Max IoU     Min IoU     Max Same Token Num   Min Same Token Num   Average Same Token Num\n")
            for dataset_name, eval_results in iou_score_for_each_reason_dataset.items():
                if eval_results == [] or not 'reason' in dataset_name:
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
                
                same_token_nums = same_token_num_for_each_reason_dataset[dataset_name]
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


                
    if 'ref' in args.selected_dataset:
        with open(f"{args.output_dir}/{ckpt_name}_referring_eval_info.txt", "w") as eval_f:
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
        if 'ref' in dataset_name or 'reason' in dataset_name:
            continue
        with open(f"{args.output_dir}/{ckpt_name}_{dataset_name}_eval_info.txt", "w") as eval_f:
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
    # model
    parser.add_argument("--base_model_path", type=str, default='')
    parser.add_argument("--lora_model_path", type=str, default='')
    # other
    # parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default='bf16', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--output_dir", type=str, default='./eval')
    args = parser.parse_args()
    main(args)
