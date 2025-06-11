#!/bin/bash

python autoregressive/train/seg.py \
    --image_path path_to_image \
    --input_text "Segment the sky in the image." \
    --clip_model_name SigLIP \
    --clip_model_path google/siglip2-large-patch16-256 \
    --vq_ckpt path_to_vq_model \
    --image_size 256 \
    --llama_model Llama_B \
    --llama_ckpt path_to_llama_ckpt \
    --output_dir "./vis_output"
    
