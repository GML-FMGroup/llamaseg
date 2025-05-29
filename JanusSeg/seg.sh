#!/bin/bash

# cd JanusSeg

python seg.py \
    --base_model_path "deepseek-ai/Janus-Pro-1B" \
    --checkpoint_path "path/to/sft/checkpoint" \
    --iamge_path "path/to/image" \
    --text "Segment the sky in the image." \
    --output_dir "path/to/output" \