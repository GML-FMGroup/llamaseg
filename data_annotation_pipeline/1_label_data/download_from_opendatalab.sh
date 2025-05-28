#!/bin/bash

# Download sa_xxxxxx.tar from OpenDataLab
# https://opendatalab.com/OpenDataLab/SA-1B/cli/main

# pip install openxlab
# pip install -U openxlab
# openxlab login # Login, input your AK/SK


# Specify the starting and ending numbers, and the program will automatically download the tar files
# Download sa_000000.tar to sa_000020.tar
SA_START_NUMBER=0
SA_END_NUMBER=20

# The tar will be downloaded to: $SAVE_PATH/OpenDataLab___SA-1B/raw
SAVE_PATH=save_path

for ((i=SA_START_NUMBER; i<=SA_END_NUMBER; i++)); do
    num=$(printf "%06d" "$i")
    file="sa_$num.tar"

    echo "Downloading $file"
    openxlab dataset download --dataset-repo OpenDataLab/SA-1B --source-path "/raw/$file" --target-path $SAVE_PATH
done
