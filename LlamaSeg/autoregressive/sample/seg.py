# Modified from:
#   LlamaGen: https://github.com/FoundationVision/LlamaGen/blob/main/autoregressive/models/gpt.py
import sys
sys.path.append('.')
sys.path.append('..')
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from torchvision.utils import save_image
import argparse
from tokenizer.tokenizer_image.vq_model import VQ_models
from autoregressive.models.llama import Llama_models
from autoregressive.models.generate import generate
from PIL import Image
import numpy as np
from torchvision import transforms
import cv2
import matplotlib.pyplot as plt
from dataset.dataset_utils import clean_text, denormalize
from autoregressive.models.io_model import IOModel as IO_Model

def main(args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = {
        "fp32": torch.float32,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
    }[args.precision]
    
    IO_model = IO_Model(args, device, precision)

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

    checkpoint = torch.load(args.llama_ckpt, map_location="cpu")
 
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

    origin_image = Image.open(args.image_path).convert('RGB')
    image = origin_image.resize((args.image_size, args.image_size))
    input_images = torch.from_numpy(np.array(image))

    _, input_image_feature, input_text_feature, attn_masks = IO_model(
        output_masks=torch.zeros(
            (1, 3, args.image_size, args.image_size),
            dtype=torch.float32,
            device=device
        ),
        input_images=input_images.unsqueeze(0),
        texts=[clean_text(args.input_text)],
        valid=torch.tensor(1),
        training=False
    )
    
    code_generate, _ = generate(
        llama_model, input_image_feature, input_text_feature, attn_masks, 
        code_len, args.codebook_size
        )


    mask = IO_model.vq_model.decode_code(code_generate, [1, args.codebook_embed_dim, latent_size, latent_size]).cpu() # output value is between [-1, 1]
    # output_mask_np = (denormalize(mask).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    output_mask_np = ((mask[0, 0] > 0).to(torch.uint8) * 255).numpy()  # binary mask
    output_mask_image = Image.fromarray(output_mask_np)

    os.makedirs(args.output_dir, exist_ok=True)
    output_mask_image.save(os.path.join(args.output_dir, 'mask.png'))
    

    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # data
    parser.add_argument("--image_path", type=str, default='', help="path to the input image")
    parser.add_argument("--input_text", type=str, default='', help="input text for segmentation")
    parser.add_argument("--resize_or_pad", type=str, choices=['resize', 'pad'], default='resize', help="whether to resize or pad the input image")
    # CLIP model
    parser.add_argument("--image_patch_size", type=int, choices=[16], default=16, help="patch size for image input")
    parser.add_argument("--clip_model_name", type=str, default='SigLIP', choices=['SigLIP', 'CLIP'], help="name of the CLIP model")
    parser.add_argument("--clip_model_path", type=str, default='google/siglip2-large-patch16-256', help="path to the CLIP or SigLIP model")
    parser.add_argument("--image_feature_dim", type=int, default=1024, help="feature dimension of image input")
    parser.add_argument("--text_feature_dim", type=int, default=1024, help="feature dimension of text input")
    parser.add_argument("--text_token_num", type=int, default=80, help="max token number of text input")
    # VQVAE model
    parser.add_argument("--vq_model", type=str, choices=list(VQ_models.keys()), default="VQ-16", help="name of the VQ model")
    parser.add_argument("--vq_ckpt", type=str, default="./vq_ds16_t2i.pt", help="ckpt path for vq model")
    parser.add_argument("--codebook_size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook_embed_dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image_size", type=int, choices=[224, 256, 384], default=256, help="input image size")
    # Llama model
    # parser.add_argument("--vocab_size", type=int, default=16384, help="vocabulary size of visual tokenizer")
    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="Llama_B", help="name of the Llama model")
    parser.add_argument("--llama_type", type=str, choices=["pretrain", "sft"], default="sft", help="type of the Llama model checkpoint")
    parser.add_argument("--llama_ckpt", type=str, required=True, help="ckpt path for llama model")
    # other
    parser.add_argument("--seed", type=int, default=0, help="random seed for reproducibility")
    parser.add_argument("--precision", type=str, default='fp32', choices=["fp32", "fp16", "bf16"], help="precision for model")
    parser.add_argument("--output_dir", type=str, default='./vis_output', help="output directory for generated masks")
    parser.add_argument("--downsample_size", type=int, default=16, help="downsample size of VQ model")
    args = parser.parse_args()
    main(args)
