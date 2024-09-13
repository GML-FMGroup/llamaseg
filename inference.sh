CUDA_VISIBLE_DEVICES=1 python autoregressive/sample/sample_seg.py \
    --vq-ckpt ./pretrained_models/vq_ds16_t2i.pt \
    --gpt-ckpt ./results/0912-1504-jsonl_ckpt_0829-GPT-B/checkpoints/0070000.pt \
    --gpt-model GPT-B \
    --image-size 256 \
    --precision bf16 \
    --img-path /data/dengjiru/dataset/LISA_dataset/coco/train2017/000000455401.jpg \
    --text "Segment the pavement in this image." \

