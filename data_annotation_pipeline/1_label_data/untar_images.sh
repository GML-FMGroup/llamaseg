#!/bin/bash

# -------------------------------need to moidify-----------------------------
TAR_PATH="tar_save_path/OpenDataLab___SA-1B/raw"
IMAGE_ROOT_PATH="path_to_SA_images_root_directory"
SA_START_NUMBER=0
SA_END_NUMBER=20
# -------------------------------need to moidify-----------------------------

mkdir -p "$IMAGE_ROOT_PATH"
cd "$TAR_PATH"

for ((i=SA_START_NUMBER; i<=SA_END_NUMBER; i++)); do
    num=$(printf "%06d" "$i")
    file="sa_$num.tar"
    if [ -f "$file" ]; then
        echo "Decompressed $file"
        if [ ! -d "$TAR_PATH/../sa_$num" ]; then
            mkdir -p "$IMAGE_ROOT_PATH/sa_$num"
        fi
        tar -xf "$file" -C "$IMAGE_ROOT_PATH/sa_$num"
    else
        echo "Skipping $file"
    fi
done

echo "All files have been decompressed."
