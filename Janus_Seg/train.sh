#!/bin/bash

cd Janus_Seg

# --batch_size 指的是单张卡的batch_size，可以根据显存调整。global batch size可以保持在64-128之间
# 预训练的必要配置参数
    # --model_type pretrain \
    # --epochs 4 \
    # --lr 2e-4 \
    # --beta2 0.95 \
    # --selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
--nnodes=1 --nproc_per_node=8 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12456 \
train.py \
    --data_path LlamaSeg_train_0119 \
    --val_data_path LlamaSeg_val_and_test_0226 \
    --pretrained_model "deepseek-ai/Janus-Pro-1B" \
    --lora_target_modules "q_proj,v_proj,gate_proj,up_proj,down_proj" \
    --lora_rank 32 \
    --batch_size 4 \
    --num_workers 8 \
    --log_every 200 \
    --selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \
    --epochs 4 \
    --lr 2e-4 \
    --model_type pretrain \
