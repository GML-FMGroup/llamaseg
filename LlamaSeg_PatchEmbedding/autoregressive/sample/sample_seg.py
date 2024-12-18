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

import os
import argparse
from tokenizer.tokenizer_image.vq_model import VQ_models
from evaluation.t5 import T5Embedder
from autoregressive.models.gpt_segment_patchemb import GPT_models
from autoregressive.models.generate_patchemb import generate
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image
import numpy as np
from torchvision import transforms

transform = transforms.Compose([
        # transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])


def resize_and_pad_image(original_image, target_size):
    original_width, original_height = original_image.size
    scale_ratio = target_size / max(original_width, original_height)
    scaled_width = int(original_width * scale_ratio)
    scaled_height = int(original_height * scale_ratio)
    scaled_image = original_image.resize((scaled_width, scaled_height))
    black_canvas = Image.new('RGB', (target_size, target_size), 'black')
    black_canvas.paste(scaled_image, (0, 0))
    return black_canvas
  

def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # create and load model
    vq_model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim)
    vq_model.to(device)
    vq_model.eval()
    checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
    vq_model.load_state_dict(checkpoint["model"])
    del checkpoint
    print(f"image tokenizer is loaded")

    # create and load gpt model
    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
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
        print(f"no need to compile model in demo") 
    

    image = Image.open(args.img_path).convert('RGB')
    image_tensor = transform(resize_and_pad_image(image, args.image_size)).unsqueeze(0).to(precision).to(device)
    print('image tensor shape', image_tensor.shape)

    # 文本部分
    assert os.path.exists(args.t5_path)
    t5_model = T5Embedder(
        device=device, 
        local_cache=True, 
        cache_dir=args.t5_path, 
        dir_or_name=args.t5_model_type,
        torch_dtype=precision,
        model_max_length=args.t5_feature_max_len,
    )

    caption_embs, emb_masks = t5_model.get_text_embeddings([args.text])
    print('caption_embs', caption_embs.sum(), caption_embs)
    print('emb_masks', emb_masks.sum(), emb_masks)


    if not args.no_left_padding:
        print(f"processing left-padding...")    
        # a naive way to implement left-padding
        new_emb_masks = torch.flip(emb_masks, dims=[-1])
        new_caption_embs = []
        for idx, (caption_emb, emb_mask) in enumerate(zip(caption_embs, emb_masks)):
            valid_num = int(emb_mask.sum().item())
            print(f'prompt {idx} token len: {valid_num}')
            new_caption_emb = torch.cat([caption_emb[valid_num:], caption_emb[:valid_num]])
            new_caption_embs.append(new_caption_emb)
        new_caption_embs = torch.stack(new_caption_embs)
    else:
        new_caption_embs, new_emb_masks = caption_embs, emb_masks

    print('text_new_emb_masks', new_emb_masks)
    text_indices = new_caption_embs * new_emb_masks[:,:, None]
    new_emb_masks = torch.cat([new_emb_masks, torch.ones(new_emb_masks.shape[0], latent_size ** 2 + 2).to(new_emb_masks.device)], dim=1)

    print('new_emb_masks',new_emb_masks.shape, new_emb_masks)

    print('----------------------------------------------text_feat test--------------------------------------')
    text_feat = torch.from_numpy(np.load(args.text_feat_path))
    print('text_feat', text_feat.shape, text_feat)
    print('text_indices', text_indices[:, -text_feat.shape[1]:].shape, text_indices[:, -text_feat.shape[1]:])
    print((text_indices[:, -text_feat.shape[1]:].cpu() - text_feat).sum())
    print('----------------------------------------------text_feat test--------------------------------------')


    qzshape = [len(text_indices), args.codebook_embed_dim, latent_size, latent_size]
    index_sample = generate(
        gpt_model, image_tensor, text_indices, latent_size ** 2, 
        new_emb_masks, 
        cfg_scale=args.cfg_scale,
        temperature=args.temperature, top_k=args.top_k,
        top_p=args.top_p, sample_logits=True, 
        )  

    print(index_sample)
    
    samples = vq_model.decode_code(index_sample, qzshape) # output value is between [-1, 1]
    print("samples", samples.shape, samples)
    save_image(samples, f"vis_output/{os.path.basename(args.img_path[:-4])}-{args.text.split(' ')[2]}.png", normalize=True, value_range=(-1, 1))

    real_mask_image = Image.open(os.path.join(args.real_mask_path)).convert('RGB')
    real_mask_tensor = transform(real_mask_image).unsqueeze(0).to(device)
    with torch.no_grad():
        _, _, [_, _, real_tokens] = vq_model.encode(real_mask_tensor)
    print('same token num: ', (real_tokens.view(-1)==index_sample.view(-1)).sum())

    print(f"./vis_output/{os.path.basename(args.img_path[:-4])}-{args.text.split(' ')[2]}.png")
    print(args.real_mask_path)
    print(args.img_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--t5-path", type=str, default='/data/dengjiru/model')
    parser.add_argument("--t5-model-type", type=str, default='flan-t5-xl')
    parser.add_argument("--t5-feature-max-len", type=int, default=120)
    parser.add_argument("--t5-feature-dim", type=int, default=2048)
    parser.add_argument("--no-left-padding", action='store_true', default=False)
    parser.add_argument("--gpt-model", type=str, choices=list(GPT_models.keys()), default="GPT-XL")
    parser.add_argument("--gpt-ckpt", type=str, default=None)
    parser.add_argument("--gpt-type", type=str, choices=['c2i', 't2i', 'segment'], default="segment", help="class->image or text->image")  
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
    parser.add_argument("--img-path", type=str, default="")
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--text_feat_path", type=str, default="")
    parser.add_argument("--real_mask_path", type=str, default="/data/dengjiru/data/LMG_semseg_1215/mask_256/ade20k")
    args = parser.parse_args()
    main(args)
