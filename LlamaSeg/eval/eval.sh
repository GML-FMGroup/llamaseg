#!/bin/bash

cd LlamaSeg

# 模型大小 Llama_B: 373M   Llama_L: 770M   Llama_H: 1.5B     

# vq_ckpt: vq_ds16_t2i.pt的路径
# llama_ckpt: 模型权重文件
# output_dir: eval结果输出目录，可以设置为results内的训练任务的名称(比如 0507-1004-SigLIP-sft)
# val_data_path: 训练集和验证集路径
# selected_dataset: eval的数据

CUDA_VISIBLE_DEVICES=0 python ./eval/eval.py \
    --vq_ckpt "vq_ds16_t2i.pt" \
    --llama_ckpt "..../checkpoints/4_0035000.pt" \
    --output_dir "./eval/0507-1004-SigLIP-sft" \
    --val_data_path LlamaSeg_val_and_test_0226 \
    --num_workers 4 \
    --image_size 256 \
    --text_token_num 80 \
    --text_feature_dim 1024 \
    --image_feature_dim 1024 \
    --clip_model_name "SigLIP" \
    --clip_model_path "google/siglip2-large-patch16-256" \
    --llama_model Llama_H \
    --selected_dataset "refcoco_val" \
    --batch_size 16 \

    # referring分割
    # --selected_dataset "refcoco_val|refcoco+_val|refcocog_val|refcoco_testA|refcoco_testB|refcoco+_testA|refcoco+_testB|refcocog_test" \

    # 闭集语义分割
    # --selected_dataset "ade20k|cocostuff" \

    # 开放词汇语义分割
    # --selected_dataset "ade847|pc459|pc59|voc" \
