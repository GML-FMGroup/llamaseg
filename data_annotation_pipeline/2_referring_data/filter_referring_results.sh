#!/bin/bash

CUDA_VISIBLE_DEVICES=0 python filter_referring_results.py \
    --data_root_path path_to_data_root_directory \
    --sa_start_num 0 \
    --sa_end_num 20
