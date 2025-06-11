#!/bin/bash

python extract_exist_semantic_data.py \
    --exist_data_path path_to_exist_data_directory \
    --train_data_save_path path_to_train_data_save_directory 


python extract_exist_referring_data.py \
    --exist_data_path path_to_exist_data_directory \
    --train_data_save_path path_to_train_data_save_directory 