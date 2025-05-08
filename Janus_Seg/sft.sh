#!/bin/bash

cd Janus_Seg

# --batch_size 指的是单张卡的batch_size，可以根据显存调整。global batch size可以保持在64-128之间
# 微调的必要配置参数
    # --model_type sft \
    # --epochs 20 \
    # --lr 1e-4 \
    # --beta2 0.99 \
    # --lr_scheduler cosine \
    # --sft_checkpoint_from_pretrain "epoch_3_step_xxx" \

    # --selected_dataset "ade20k|cocostuff" \   # 语义分割任务
    # or
    # --selected_dataset "refcoco|refcoco+|refcocog|refclef" \   # referring分割任务


CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun \
--nnodes=1 --nproc_per_node=8 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12457 \
train.py \
    --data_path /data/wengtengjin/DJR_project/data/LlamaSeg_val_and_test_0226 \
    --val_data_path /data/wengtengjin/DJR_project/data/LlamaSeg_val_and_test_0226 \
    --pretrained_model "deepseek-ai/Janus-Pro-1B" \
    --lora_target_modules "q_proj,v_proj,gate_proj,up_proj,down_proj" \
    --lora_rank 32 \
    --num_workers 8 \
    --batch_size 16 \
    --log_every 200 \
    --selected_dataset "refcoco|refcoco+|refcocog|refclef" \
    --model_type sft \
    --epochs 20 \
    --lr 1e-4 \
    --beta2 0.99 \
    --lr_scheduler cosine \
    --sft_checkpoint_from_pretrain checkpoints/epoch_3_step_xxx
