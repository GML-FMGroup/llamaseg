#!/bin/bash

# -------------------------------need to moidify-----------------------------
# path
PROJECT_PATH="./"
IMAGE_ROOT_PATH="path_to_SA_images_root_directory"
QWEN_MODEL_PATH="path_to_Qwen_model_directory"

# SA folder start and end numbers
SA_START_NUMBER=0
SA_END_NUMBER=20
# -------------------------------need to moidify-----------------------------


# cd $PROJECT_PATH
LABEL_SAVE_PATH="$PROJECT_PATH/txt_results"

for ((i=SA_START_NUMBER; i<=SA_END_NUMBER; i++)); do
    num=$(printf "%06d" "$i")
    dir_name="sa_$num"

    CUDA_VISIBLE_DEVICES=0 python generate_labels.py \
        --image_root_path "$IMAGE_ROOT_PATH/$dir_name" \
        --sa_number "$dir_name" \
        --label_save_path "$LABEL_SAVE_PATH/$dir_name.txt" \
        --model_path $QWEN_MODEL_PATH
done