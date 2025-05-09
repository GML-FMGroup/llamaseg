#!/bin/bash

cd LlamaSeg

# 模型大小 Llama_B: 373M   Llama_L: 770M   Llama_H: 1.5B     
# --batch_size 指的是单张卡的batch_size，可以根据显存调整。global batch size可以保持在64-128之间
# 微调的必要配置参数
    # --llama_type  \
    # --epochs 20 \
    # --lr 1e-4 \
    # --beta2 0.99 \
    # --weight_decay 0 \
    # --lr_scheduler "cosine" \
    # --sft_checkpoint_from_pretrain "预训练权重路径.pt" \

    # --selected_dataset "ade20k|cocostuff" \   # 语义分割任务
    # or
    # --selected_dataset "refcoco|refcoco+|refcocog|refclef" \   # referring分割任务


CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
--nnodes=1 --nproc_per_node=4 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12452 \
autoregressive/train/train.py \
    --vq_ckpt vq_ds16_t2i.pt \
    --data_path LlamaSeg_train_0119 \
    --val_data_path LlamaSeg_val_0119 \
    --num_workers 6 \
    --batch_size 24 \
    --llama_model Llama_H \
    --image_size 256 \
    --text_token_num 80 \
    --text_feature_dim 1024 \
    --image_feature_dim 1024 \
    --clip_model_name SigLIP \
    --clip_model_path google/siglip2-large-patch16-256 \
    --selected_dataset "refcoco|refcoco+|refcocog|refclef" \
    --log_every 200 \
    --ckpt_every_step 10000 \
    --sft_checkpoint_from_pretrain "/data/dengjiru/project/LlamaSeg_424/results/0425-0146-SigLIP-resume-llama-0p77B/checkpoints/3_0180660.pt" \
    --llama_type sft \
    --lr_scheduler "cosine" \
    --lr 1e-4 \
    --epochs 20 \
    --beta2 0.99 \
    --weight_decay 0


    # CLIP
    # --image_size 224 \
    # --text_token_num 80 \
    # --text_feature_dim 512 \
    # --image_token_num 196 \
    # --image_feature_dim 768 \
    # --clip_model_name "CLIP" \

    # SigLIP
    # --image_size 256 \
    # --text_token_num 80 \
    # --text_feature_dim 1024 \
    # --image_token_num 256 \
    # --image_feature_dim 1024 \
    # --clip_model_name "SigLIP" \
