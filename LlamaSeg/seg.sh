#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python autoregressive/sample/seg.py \
    --image_path /nfsdata2/djr/data/LISA_dataset/ade20k/images/validation/ADE_val_00000002.jpg \
    --input_text "Segment the sky in the image." \
    --clip_model_name SigLIP \
    --clip_model_path google/siglip2-large-patch16-256 \
    --vq_ckpt /data/dengjiru/project/segmentation-with-gpt/models/vq_ds16_t2i.pt \
    --image_size 256 \
    --llama_model Llama_B \
    --llama_type sft \
    --llama_ckpt /nfsdata2/djr/project/LlamaSeg_424/results/0529-1330-SigLIP-sft-GPT-0p77B/checkpoints/19_0020600.pt \
    --output_dir "./vis_output"
    
# python autoregressive/sample/seg.py \
#     --image_path /nfsdata2/djr/data/LISA_dataset/ade20k/images/validation/ADE_val_00000002.jpg \
#     --input_text "Segment the sky in the image." \
#     --clip_model_name SigLIP \
#     --clip_model_path google/siglip2-large-patch16-256 \
#     --vq_ckpt /data/dengjiru/project/segmentation-with-gpt/models/vq_ds16_t2i.pt \
#     --image_size 256 \
#     --llama_model Llama_L \
#     --llama_ckpt /nfsdata2/djr/project/LlamaSeg_VQ_0227/results/2/checkpoints/0115065.pt \
#     --output_dir "./vis_output"
