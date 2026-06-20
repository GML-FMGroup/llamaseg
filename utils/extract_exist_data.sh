#!/bin/bash

python extract_exist_semantic_data.py \
    --exist_data_path /data/dengjiru/project/segmentation-with-gpt/Dataset/Exist_dataset/ \
    --train_data_save_path /data/dengjiru/project/segmentation-with-gpt/Dataset/Training_data/ 


python extract_exist_referring_data.py \
    --exist_data_path /data/dengjiru/project/segmentation-with-gpt/Dataset/Exist_dataset/ \
    --train_data_save_path /data/dengjiru/project/segmentation-with-gpt/Dataset/Training_data/