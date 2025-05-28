#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python generate_referring_data.py \
    --data_root_path path_to_data_root_directory \
    --image_root_path path_to_SA_images_root_directory \
    --model_path path_to_Qwen_model_directory \
    --sa_start_num 0 \
    --sa_end_num 20
