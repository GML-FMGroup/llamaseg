#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
--nnodes=1 --nproc_per_node=8 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12457 \
train.py \
    --data_path path_to_LlamaSeg_train \
    --pretrained_model "deepseek-ai/Janus-Pro-1B" \
    --lora_target_modules "q_proj,v_proj,gate_proj,up_proj,down_proj" \
    --lora_rank 32 \
    --log_every 200 \
    --num_workers 8 \
    --selected_dataset "ade20k|cocostuff" \
    --model_type sft \
    --batch_size 16 \
    --epochs 20 \
    --beta2 0.99 \
    --lr 1e-4 \
    --lr_scheduler cosine \
    --sft_checkpoint_from_pretrain "path/to/pretrained/checkpoint" \
