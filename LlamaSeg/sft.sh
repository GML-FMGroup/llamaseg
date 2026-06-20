#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
--nnodes=1 --nproc_per_node=8 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12452 \
autoregressive/train/train.py \
    --vq_ckpt path_to_vq_ds16_t2i.pt \
    --data_path path_to_LlamaSeg_train \
    --llama_model Llama_B \
    --image_size 256 \
    --text_token_num 80 \
    --text_feature_dim 1024 \
    --image_feature_dim 1024 \
    --clip_model_name "SigLIP" \
    --clip_model_path google/siglip2-large-patch16-256 \
    --selected_dataset "refcoco|refcoco+|refcocog|refclef" \
    --sft_checkpoint_from_pretrain "./results/xxxx/checkpoints/3_00xxxxx.pt" \
    --log_every 200 \
    --num_workers 12 \
    --batch_size 32 \
    --llama_type sft \
    --lr_scheduler "cosine" \
    --lr 1e-4 \
    --epochs 20 \
    --beta2 0.99 \
    --weight_decay 0
