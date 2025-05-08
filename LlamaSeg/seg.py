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
from autoregressive.models.llama import Llama_models
from autoregressive.models.generate import generate
from autoregressive.models.io_model import IOModel
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from dataset.dataset_utils import clean_text, show_mask, visualize_images, denormalize, calculate_iou, calculate_resize_factor_and_put_zeros
  

def main(args):
    os.makedirs('vis_output', exist_ok=True)
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    
    IO_model = IOModel(args, device, precision)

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

    # llama_model.enable_attn_collection()

    # if args.compile:
    #     print(f"compiling the model...")
    #     llama_model = torch.compile(
    #         llama_model,
    #         mode="reduce-overhead",
    #         fullgraph=True
    #     ) # requires PyTorch 2.0 (optional)
    # else:
    #     print(f"no need to compile model in demo") 
    

    origin_image = Image.open(args.image_path).convert('RGB')
    image = origin_image.resize((args.image_size, args.image_size))
    input_images = torch.from_numpy(np.array(image))

    _, input_image_feature, input_text_feature, attn_masks = IO_model(
        output_masks=torch.zeros(1, 3, 256, 256),  # make a fake gt mask
        input_images=input_images.unsqueeze(0),
        texts=[args.input_text],
        valid=torch.tensor(1),
        training=False
    )
    
    code_generate, _ = generate(
        llama_model, input_image_feature, input_text_feature, attn_masks, 
        code_len, args.codebook_size, "greedy"
        )
    # 生成masks并二值化
    masks_generate = IO_model.vq_model.decode_code(code_generate, [1, args.codebook_embed_dim, latent_size, latent_size]).cpu() # output value is between [-1, 1]
    # binary_masks_generate = (masks_generate[0][0] > 0).float()

    print("masks_generate", masks_generate.shape, masks_generate)
    save_name = os.path.basename(args.image_path[:-4]) + '-' + args.input_text.split(' ')[2] + '.png'
    save_image(masks_generate, f"vis_output/{save_name}", normalize=True, value_range=(-1, 1))

    # llama_model.disable_attn_collection()
    # for layer in llama_model.layers:
    #     layer.attention.kv_cache = None
    # with torch.no_grad():
    #     _, _, _, attn_masks = IO_model(
    #     output_masks=torch.zeros(1, 3, 256, 256),
    #     input_images=input_images.unsqueeze(0),
    #     texts=[args.input_text],
    #     valid=torch.tensor(1),
    #     training=True
    #     )
    #     logits, _ = llama_model(
    #         input_token_idx = code_generate,
    #         input_image_feature=input_image_feature, 
    #         input_text_feature=input_text_feature,
    #         targets=None, 
    #         mask=attn_masks, 
    #         valid=torch.tensor(1),
    #     )

    # attn_matrices = llama_model.attn_matrices

    # # 可视化第一个样本、第一层的注意力
    # sample_idx = 0
    # layer_idx = len(attn_matrices) // 2
    # attn = attn_matrices[layer_idx][sample_idx].mean(0).float()
    
    # print('attn', attn.shape)
    # attn = attn[-256:, -256:]
    # plt.imshow(attn.cpu().numpy())
    # plt.xticks(np.arange(0, 256, 16))  # 设置刻度间隔
    # plt.yticks(np.arange(0, 256, 16))  # 设置刻度间隔
    # plt.tick_params(labelsize=0)
    # plt.colorbar()
    # plt.savefig(f'vis_output/attn-{save_name}.png')




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # data
    parser.add_argument("--image_path", type=str, default='ade20k/images/validation/ADE_val_00000001.jpg')
    parser.add_argument("--input_text", type=str, default='Segment the building in the image.')
    parser.add_argument("--resize_or_pad", type=str, choices=['resize', 'pad'], default='resize')
    # CLIP model
    parser.add_argument("--image_patch_size", type=int, choices=[8, 14, 16], default=16)
    parser.add_argument("--clip_model_name", type=str, default='SigLIP')
    parser.add_argument("--clip_model_path", type=str, default='siglip2-large-patch16-256')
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
    parser.add_argument("--llama_type", type=str, choices=['pretrain', 'sft'], default="sft")
    parser.add_argument("--llama_model", type=str, choices=list(Llama_models.keys()), default="llama_L")
    parser.add_argument("--llama_ckpt", type=str, default="", help="ckpt path for resume training")
    # other
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", type=str, default='bf16', choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--output_dir", type=str, default='./eval')
    args = parser.parse_args()
    main(args)