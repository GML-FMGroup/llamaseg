#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python filter_groundingdino_results.py \
    --data_root_path path_to_data_root_directory \
    --image_root_path path_to_SA_images_root_directory \
    --train_images_save_path path_to_train_images_save_directory \
    --sa_start_num 0 \
    --sa_end_num 20 \
    --model_path path_to_Qwen_model_directory
