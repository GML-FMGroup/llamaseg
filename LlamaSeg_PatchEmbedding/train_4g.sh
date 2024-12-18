#!/bin/bash

cd /data/dengjiru/project/LMG_1215_patchemb

torchrun \
--nnodes=1 --nproc_per_node=4 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12348 \
autoregressive/train/train_segment.py \
    --image-size 256 \
    --gpt-model GPT-XL \
    --jsonl-path /data/dengjiru/data/LMG_semseg_1215/jsonl_totrain_ade20k_1215 \
    --selected_dataset ade20k \
    --text-token-num 120 \
    --text-feature-dim 2048 \
    --vq-ckpt /data/dengjiru/project/LMG_1215_vqencode/pretrained_models/vq_ds16_t2i.pt \
    --epochs  100 \
    --global-batch-size 128 \
    --log-every 50 \
    --train-img-save-dir ./results/training_image/1215-ADE-ptemb-XL \
    --weight-decay 0 \
    --gpt-emb-pretrain /data/dengjiru/project/LMG_1215_vqencode/pretrained_models/t2i_XL_stage1_256.pt \
    --ckpt-every 1 \
    --train-log "1215，用ade20k的15提取数据，尝试利用预训练的emb，用patch embedding处理输入图像" \

