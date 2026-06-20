#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

python seg.py \
    --base_model_path /nfsdata2/djr/model/Janus-Pro-1B \
    --checkpoint_path /nfsdata2/djr/project/Janus_0404/results/0609-0453-7B-ad_co/checkpoints/epoch_8_step_94527_end \
    --image_path /nfsdata2/djr/data/LISA_dataset/ade20k/annotations/training/ADE_train_00000001.png \
    --text "Segment the sky in the image." \
    --output_dir "./seg_output" \
