#!/bin/bash

# 0912-1503

CUDA_VISIBLE_DEVICES=0,3 torchrun \
--nnodes=1 --nproc_per_node=2 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12203 \
autoregressive/train/train_segment.py \
    --image-size 256 \
    --gpt-model GPT-B \
    --data-path /data/dengjiru/dataset/LlamaGenSamSeg/jsonl_ckpt_0829 \
    --text-feat-path /data/dengjiru/dataset/LlamaGenSamSeg/text_feature \
    --vq-ckpt /data/dengjiru/project/LlamaGen/pretrained_models/vq_ds16_t2i.pt \
    --no-compile \
    --epochs  1000 \
    --global-batch-size 16 \
    --log-every 50 \
    --ckpt-every 10000 \
    --weight-decay 0 \
    --dropout-p 0 \
    --train-img-save-dir /data/dengjiru/project/LlamaGen_SAM_0909/results/training_image/0912_1503_B_ckpt0829_allzero

