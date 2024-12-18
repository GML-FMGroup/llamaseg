import sys
sys.path.append('.')
sys.path.append('..')
import torch
from torchvision.utils import save_image
import os
from tokenizer.tokenizer_image.vq_model import VQ_models
from PIL import Image
import numpy as np
from torchvision import transforms
import argparse

def main(args):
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

    precision = {'none': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}[args.precision]
    latent_size = args.image_size // args.downsample_size
    qzshape = [1, args.codebook_embed_dim, latent_size, latent_size]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    
    m1 = Image.open("/data/dengjiru/project/LMG_1114/test_images/m1.png").convert('RGB')
    m1_tensor = transform(m1).unsqueeze(0).to(device)
    print((transforms.ToTensor()(m1)[0] == 1).sum())
    # assert 1==2
    with torch.no_grad():
        _, _, [_, _, m1_tokens] = vq_model.encode(m1_tensor)

    m2 = Image.open("/data/dengjiru/project/LMG_1114/test_images/m2.png").convert('RGB')   
    m2_tensor = transform(m2).unsqueeze(0).to(device)
    print((transforms.ToTensor()(m2)[0] == 1).sum())
    with torch.no_grad():
        _, _, [_, _, m2_tokens] = vq_model.encode(m2_tensor)

    print('same token num: ', (m1_tokens.view(-1)==m2_tokens.view(-1)).sum())
    print('origin m1 m2 same token num: ', (transforms.ToTensor()(m1)[0] == transforms.ToTensor()(m2)[0]).sum())

    m1_sample = vq_model.decode_code(m1_tokens, qzshape)
    save_image(m1_sample*0.5+0.5, "/data/dengjiru/project/LMG_1114/test_images/m1_rebuild.png")
    m1_sample = (m1_sample > 0).int()

    print(m1_sample.shape, m1_sample.sum())
    m1_sample[m1_sample==0] = -1
    print('m1 same pixel num: ', (m1_sample.cpu()[0, 1]==transforms.ToTensor()(m1)[0]).sum())
    print('m1 m2 same pixel num: ', (m1_sample.cpu()[0, 1]==transforms.ToTensor()(m2)[0]).sum())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", type=str, default='bf16', choices=["none", "fp16", "bf16"])
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq-ckpt", type=str, default='/data/dengjiru/project/LMG_1114/pretrained_models/vq_ds16_t2i.pt', help="ckpt path for vq model")
    parser.add_argument("--codebook-size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook-embed-dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--image-size", type=int, choices=[256, 384, 512], default=256)
    parser.add_argument("--downsample-size", type=int, choices=[8, 16], default=16)
    args = parser.parse_args()
    main(args)
