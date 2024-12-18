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
import time
import argparse
from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.gpt_segment_vqinput import GPT_models
from autoregressive.models.generate_vqinput import generate
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image
import numpy as np
from torchvision import transforms
from dataset.segment_eval import build_dataset_eval
import cv2

to_pil = transforms.ToPILImage()
to_tensor = transforms.ToTensor()
transform_for_vqencode = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
])


def calculate_resize_factor_and_put_zeros(tensor, origin_shape):
    # 获取原始tensor的形状
    tensor_size = tensor.shape[0]
    
    # 获取shape的形状（来源于image.size, 所以宽度在前）
    original_width, original_height = origin_shape[0], origin_shape[1]
    
    # 计算最长边的比例
    scale_factor = min(original_height, original_width) / max(original_height, original_width)
    # print(scale_factor)

    if original_height > original_width:
        # crop_height = tensor_size
        crop_width = int(tensor_size * scale_factor)
        tensor[:, crop_width:] = 0
    else:
        crop_height = int(tensor_size * scale_factor)
        # crop_width = tensor_size
        tensor[crop_height:, :] = 0
    # print(crop_width, crop_height)

    return tensor


def calculate_iou(mask1, mask2):
    """
    计算两个形状相同的 mask 之间的 IoU。

    参数:
    mask1 (torch.Tensor): 第一个 mask，形状为 (H, W) 或 (B, H, W)。
    mask2 (torch.Tensor): 第二个 mask，形状为 (H, W) 或 (B, H, W)。
    origin_mask_size: masks原始的像素大小

    返回:
    iou (torch.Tensor): 计算得到的 IoU 值，形状为 (B,) 或 标量。
    """
    # 确保两个 mask 的形状相同
    assert mask1.shape == mask2.shape, "两个 mask 的形状必须相同"
    # 计算交集
    intersection = torch.logical_and(mask1, mask2).sum(dim=(-1, -2))
    # 计算并集
    union = torch.logical_or(mask1, mask2).sum(dim=(-1, -2))
    # 计算 IoU
    iou = (intersection.float() + 1e-7) / (union.float() + 1e-7)
    return iou


# mask_color = np.array([0.60503946, 0.49428398, 0.97695492, 0.6])
def put_mask_on_original_image(mask, image):
    h, w = image.shape[0], image.shape[1]
    


# def process_image(original_image):
#     original_width, original_height = original_image.size
#     scale_ratio = 256 / max(original_width, original_height)
#     scaled_width = int(original_width * scale_ratio)
#     scaled_height = int(original_height * scale_ratio)
#     scaled_image = original_image.resize((scaled_width, scaled_height))
#     black_canvas = Image.new('RGB', (1024, 1024), 'black')
#     black_canvas.paste(scaled_image, (0, 0))
#     return black_canvas


def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    # create and load model
    vq_model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim)
    vq_model.to(device=device, dtype=precision)
    vq_model.eval()
    checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
    vq_model.load_state_dict(checkpoint["model"])
    del checkpoint
    print(f"image tokenizer is loaded")

    # create and load gpt model
    latent_size = args.image_size // args.downsample_size
    gpt_model = GPT_models[args.gpt_model](
        block_size=latent_size ** 2,
        text_token_num=args.text_token_num,
        model_type=args.gpt_type,
    ).to(device=device, dtype=precision)

    checkpoint = torch.load(args.gpt_ckpt, map_location="cpu")
    if "model" in checkpoint:  # ddp
        model_weight = checkpoint["model"]
    elif "module" in checkpoint: # deepspeed
        model_weight = checkpoint["module"]
    elif "state_dict" in checkpoint:
        model_weight = checkpoint["state_dict"]
    else:
        raise Exception("please check model weight")

    gpt_model.load_state_dict(model_weight, strict=True)
    gpt_model.eval()
    del checkpoint
    print(f"gpt model is loaded")

    if args.compile:
        print(f"compiling the model...")
        gpt_model = torch.compile(
            gpt_model,
            mode="reduce-overhead",
            fullgraph=True
        ) # requires PyTorch 2.0 (optional)
    else:
        print(f"no need to compile model in evaluation") 


    # iou_counts_for_each_datasets是一个集合, 每个item是一个list, 保存iou分数
    dataset = build_dataset_eval(args, transform_for_vqencode)
    iou_score_for_each_dataset = {ds_name: {} for ds_name in args.selected_dataset.split('|')}
    same_token_num_for_each_dataset = {ds_name: {} for ds_name in args.selected_dataset.split('|')}
    for ds_name in args.selected_dataset.split('|'):
        os.makedirs(os.path.join(args.output_dir, "masks", ds_name), exist_ok=True)
    
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    )

    num = 0
    for output_mask_code, output_mask_image, input_image, text_feat_padding, attn_mask, ds_name, mask_name, object_name, original_image_size in loader:
        output_mask_code = output_mask_code.to(device)
        output_mask_image = output_mask_image.to(precision).to(device)
        input_image = input_image.to(device)
        text_feat_padding = text_feat_padding.to(precision).to(device)
        attn_mask = attn_mask.to(device)
        # print('---------------------------------------------loader--------------------------------------------')
        # print('output_mask_code', output_mask_code.shape)
        # print('output_mask_image', output_mask_image.shape)
        # print('input_image', input_image.shape)
        # print('text_feat_padding', text_feat_padding.shape)
        # print('attn_mask', attn_mask.shape, attn_mask)
        # print('ds_name', ds_name)
        # print('mask_name', mask_name)
        # print('object_name', object_name)
        # print('original_image_size', original_image_size)
        # print('---------------------------------------------loader--------------------------------------------')

        # 生成code
        with torch.no_grad():
            code_generate = generate(
                gpt_model, input_image, text_feat_padding, latent_size ** 2, 
                attn_mask, 
                cfg_scale=args.cfg_scale,
                temperature=args.temperature, top_k=args.top_k,
                top_p=args.top_p, sample_logits=True, 
                )
        
        # print('code_generate', code_generate.shape, code_generate)

        # gt的code生成，比较相同的token数量
        # gt_masks_tensor_for_encode = torch.stack([transform_for_vqencode(gt_masks_tensor) for gt_masks_tensor in gt_masks_tensors], dim=0)
        # with torch.no_grad():
        #     _, _, [_, _, indices] = vq_model.encode(input_image)
        # gt_masks_codes = indices.reshape(input_image.shape[0], -1)
        same_token_nums = (code_generate.reshape(input_image.shape[0], -1) == output_mask_code).sum(dim=-1)
        # print('same_token_nums', same_token_nums.shape, same_token_nums)

        # 生成masks并二值化
        masks_generate = vq_model.decode_code(code_generate, [input_image.shape[0], args.codebook_embed_dim, latent_size, latent_size]) # output value is between [-1, 1]
        # save_image(samples, f"vis_output/{os.path.basename(args.img_path[:-4])}-{args.text.split(' ')[2]}.png", normalize=True, value_range=(-1, 1))
        binary_masks_generate = (masks_generate[:, 1] > 0).int()
        # print('masks_generate', masks_generate.shape, masks_generate)
        # assert 1==2

        # gt的masks
        # gt_tensor_binary = (output_mask_image > 0).int()

        # 以每张图的原始比例和尺寸计算iou
        # original_sizes = [origin_image.shape for origin_image in output_mask_image]
        # print('binary_masks_generate', binary_masks_generate.shape, binary_masks_generate)
        # print('gt_tensor_binary', gt_tensor_binary.shape, gt_tensor_binary)
        # iou_scores = calculate_iou(binary_masks_generate, gt_tensor_binary, (256, 256))

        # 每张图输出结果
        for i in range(input_image.shape[0]):
            # print("binary_masks_generate[i]", binary_masks_generate[i].shape, binary_masks_generate[i].sum(), binary_masks_generate[i])
            # assert 1==2
            current_mask = calculate_resize_factor_and_put_zeros(binary_masks_generate[i], original_image_size[i])
            iou_scores = calculate_iou(current_mask, output_mask_image[i][0])
            # print("iou_scores", iou_scores)
            if object_name[i] not in iou_score_for_each_dataset[ds_name[i]]:
                iou_score_for_each_dataset[ds_name[i]][object_name[i]] = [iou_scores.cpu().item()]
            else:
                iou_score_for_each_dataset[ds_name[i]][object_name[i]].append(iou_scores.cpu().item())

            # 输出mask图片
            mask_save_path = os.path.join(args.output_dir, "masks", ds_name[i], f"{iou_scores:.4f}_{same_token_nums[i]}_{mask_name[i]}.png")
            # Image.fromarray((binary_masks_generate[i]*255).cpu().numpy(), mode='L').save(mask_save_path)
            save_image(masks_generate[i].cpu(), mask_save_path, normalize=True, value_range=(-1, 1))
            
            # 输出叠加的原图
            # stacked_images = put_mask_on_original_image(binary_masks_generate[i], origin_images[i])
            # save_path = os.path.join(args.output_dir, "stacked_images", ds_names[i], f"{iou_scores[i]:.3f}_{same_token_nums[i]}_{object_names[i]}_{file_names[i]}.jpg")
            # stacked_images.save(save_path)
            

        #     num += 1
        # if num > 1:
            # break


    # print('iou_counts_for_each_datasets', iou_counts_for_each_datasets)

    for ds_name, eval_results in iou_score_for_each_dataset.items():
        # 打开文件准备写入评估信息
        with open(f"{args.output_dir}/eval_info_{ds_name}.txt", "w") as eval_f:
            # 统计整个评估数据集的数量大小
            total_eval_count = sum(len(scores) for scores in eval_results.values())
            eval_f.write(f"验证集图片数量: {total_eval_count}\n")

            # 计算每个类别的平均分数的平均值
            avg_scores = [sum(scores) / len(scores) for scores in eval_results.values()]
            avg_of_avg_scores = sum(avg_scores) / len(avg_scores)
            eval_f.write(f"类别平均分数的平均分数: {avg_of_avg_scores:.4f}\n")

            # 计算所有评估结果iou的平均分数
            all_scores = [score for scores in eval_results.values() for score in scores]
            overall_avg_score = sum(all_scores) / len(all_scores)
            eval_f.write(f"所有的平均分数: {overall_avg_score:.4f}\n")

            # 对每个类别的评估结果按平均分数由大到小排序
            sorted_categories = sorted(eval_results.items(), key=lambda x: sum(x[1]) / len(x[1]), reverse=True)

            # 写入每个类别各自的数据数量、最高分数、最低分数和平均分数
            eval_f.write("\n各个类别验证结果:\n")
            eval_f.write(f"Class                 Count      Max        Min        Average score\n")
            for category, scores in sorted_categories:
                count = len(scores)
                max_score = max(scores)
                min_score = min(scores)
                avg_score = sum(scores) / count
                eval_f.write(f"{category:<21} {count:<10} ")
                eval_f.write(f"{max_score:.5f}".ljust(11))
                eval_f.write(f"{min_score:.5f}".ljust(11))
                eval_f.write(f"{avg_score:.5f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-jsonl-path", type=str, required=True)
    parser.add_argument("--selected_dataset", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    # parser.add_argument("--t5-path", type=str, default='/dengjiru/model')
    # parser.add_argument("--t5-model-type", type=str, default='flan-t5-xl')
    # parser.add_argument("--t5-feature-max-len", type=int, default=120)
    parser.add_argument("--text-feature-dim", type=int, default=2048)
    # parser.add_argument("--no-left-padding", action='store_true', default=False)
    parser.add_argument("--gpt-model", type=str, choices=list(GPT_models.keys()), default="GPT-XL")
    parser.add_argument("--gpt-ckpt", type=str, default=None)
    parser.add_argument("--gpt-type", type=str, choices=['segment'], default="segment", help="class->image or text->image")  
    parser.add_argument("--text-token-num", type=int, default=120, help="max token number of condition input")
    parser.add_argument("--precision", type=str, default='bf16', choices=["none", "fp16", "bf16"]) 
    parser.add_argument("--compile", action='store_true', default=False)
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq-ckpt", type=str, default=None, help="ckpt path for vq model")
    parser.add_argument("--codebook-size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook-embed-dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image-size", type=int, choices=[256, 384, 512], default=256)
    parser.add_argument("--downsample-size", type=int, choices=[8, 16], default=16)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=1, help="top-k value to sample with")
    parser.add_argument("--temperature", type=float, default=1.0, help="temperature value to sample with")
    parser.add_argument("--top-p", type=float, default=1.0, help="top-p value to sample with")
    parser.add_argument("--output-dir", type=str, default="./eval_outputs")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    main(args)
