import sys
sys.path.append('.')
sys.path.append('..')

import torch
import torch.nn.functional as F

import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

# from tokenizer.tokenizer_image.vq_model import VQ_models
# from tokenizer.tokenizer_image.vq_model_gray import VQ_models
from tokenizer.tokenizer_image.vq_model_simple_ae import VQ_models
from dataset.augmentation import center_crop_arr
from dataset.dataset_train_vq import build_dataset
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms as transforms
from torchvision.utils import save_image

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
    assert mask1.shape == mask2.shape, f"两个 mask 的形状必须相同 {mask1.shape} {mask2.shape}"
    # 计算交集
    intersection = torch.logical_and(mask1, mask2).sum(dim=(-1, -2))
    # 计算并集
    union = torch.logical_or(mask1, mask2).sum(dim=(-1, -2))
    # 计算 IoU
    iou = (intersection.float() + 1e-7) / (union.float() + 1e-7)
    return iou


def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # create and load model
    model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim)
    model.to(device)
    model.eval()
    checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
    if "ema" in checkpoint:  # ema
        model_weight = checkpoint["ema"]
    elif "model" in checkpoint:  # ddp
        model_weight = checkpoint["model"]
    elif "state_dict" in checkpoint:
        model_weight = checkpoint["state_dict"]
    else:
        raise Exception("please check model weight")
    model.load_state_dict(model_weight)
    del checkpoint

    # transform = transforms.Compose([
    #     transforms.Resize((args.image_size, args.image_size)),
    #     transforms.ToTensor(),
    #     transforms.Normalize(mean=0.5, std=0.5, inplace=True)
    # ])
    transform = None
    dataset = build_dataset(args, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=int(args.global_batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    print(f"Dataset contains {len(dataset):,} images ({args.data_path})")

    # output dir
    os.system(f"rm -r {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    min_iou = 1
    count = 0
    for masks, bin_masks, mask_names in tqdm(loader):
        masks = masks.to(device, non_blocking=True)
        bin_masks = bin_masks.to(device, non_blocking=True)
        with torch.no_grad():
            latent, _, [_, _, indices] = model.encode(masks)
            # print(indices)
            output_masks = model.decode_code(indices, latent.shape) # output value is between [-1, 1]
            # output_masks = model.decode(latent)

        output_masks = output_masks[:, 0]
        # output_masks = output_masks.squeeze(1)
        bin_output_masks = torch.zeros_like(output_masks)
        bin_output_masks[output_masks > 0.5] = 1
        # save_image(bin_output_masks[0].cpu(), 'vis_output/bin_output_masks.png', normalize=True, value_range=(0, 1))
        # save_image(bin_masks[0].cpu(), 'vis_output/bin_masks.png', normalize=True, value_range=(0, 1))

        ious = calculate_iou(bin_masks.squeeze(1), bin_output_masks)
        batch_min_iou, idx = ious.min(), ious.argmin()
        count += (ious < 0.8).sum()
        if batch_min_iou < min_iou:
            save_image(output_masks[idx], f"{args.output_dir}/{batch_min_iou:.3f}_{mask_names[idx].replace(' ', '_')}.png", normalize=True, value_range=(0, 1))
        # for k, mask in enumerate(output_masks):

        # break
    print(count)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, default="output_vq_demo")
    parser.add_argument("--suffix", type=str, default="tokenizer_image")
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    # parser.add_argument("--vq-ckpt", type=str, default="/data/dengjiru/project/LMG_1215_vqencode/pretrained_models/vq_ds16_t2i.pt", help="ckpt path for vq model")
    parser.add_argument("--vq-ckpt", type=str, default="/data/dengjiru/project/LlamaSeg_VQ_0227/results_tokenizer_image/007-VQ-16/checkpoints/0017115.pt", help="ckpt path for vq model")
    parser.add_argument("--codebook-size", type=int, default=512, help="codebook size for vector quantization")
    parser.add_argument("--codebook-embed-dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image-size", type=int, choices=[256, 384, 448, 512, 1024], default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--selected_dataset", type=str, default='ade20k')
    parser.add_argument("--data_path", type=str, default='')
    parser.add_argument("--global-batch-size", type=int, default=128)
    args = parser.parse_args()
    main(args)