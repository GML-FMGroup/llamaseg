#!/bin/bash

cd LlamaSeg

# 模型大小 Llama_B: 373M   Llama_L: 770M   Llama_H: 1.5B      
# --batch_size 指的是单张卡的batch_size，可以根据显存调整。global batch size可以保持在64-128之间
# 预训练的必要配置参数
    # --llama_type pretrain \
    # --epochs 4 \
    # --lr 2e-4 \
    # --weight_decay 5e-2 \
    # --beta2 0.95 \
    # --selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \

# 模型大小 Llama_B: 373M   Llama_L: 770M   Llama_H: 1.5B      


CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
--nnodes=1 --nproc_per_node=1 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12454 \
autoregressive/train/train.py \
    --vq_ckpt vq_ds16_t2i.pt \
    --data_path LlamaSeg_train_0119 \
    --val_data_path LlamaSeg_val_and_test_0226 \
    --llama_model Llama_H \
    --llama_type pretrain \
    --image_size 256 \
    --text_token_num 80 \
    --text_feature_dim 1024 \
    --image_feature_dim 1024 \
    --clip_model_name SigLIP \
    --clip_model_path google/siglip2-large-patch16-256 \
    --selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \
    --num_workers 6 \
    --batch_size 24 \
    --epochs 4 \
    --lr 2e-4 \
    --weight_decay 5e-2 \
    --beta2 0.95 \
    --log_every 100 \
    --ckpt_every_step 10000 



# 对于分辨率是256的输入图像
    # --image_size 256 \
    # --clip_model_name SigLIP \
    # --clip_model_path google/siglip2-large-patch16-256 \

# 对于分辨率是384的输入图像
    # --image_size 384 \
    # --clip_model_name SigLIP \
    # --clip_model_path google/siglip2-large-patch16-384 \


# 中断恢复可以用
    # --llama_ckpt_for_resume path_to_checkpoint.pt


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
