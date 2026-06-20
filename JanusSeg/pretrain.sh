#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
--nnodes=1 --nproc_per_node=8 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12456 \
train.py \
    --data_path path_to_LlamaSeg_train \
    --pretrained_model "deepseek-ai/Janus-Pro-1B" \
    --lora_rank 32 \
    --batch_size 16 \
    --lora_target_modules "q_proj,v_proj,gate_proj,up_proj,down_proj" \
    --log_every 200 \
    --num_workers 8 \
    --selected_dataset "refcoco|refcoco+|refcocog|refclef|sa" \
    --model_type pretrain \
    --epochs 4 \
    --beta2 0.95 \
    --lr 2e-4
