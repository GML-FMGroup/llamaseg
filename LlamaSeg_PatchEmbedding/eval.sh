cd /data/dengjiru/project/LMG_1215_patchemb

CUDA_VISIBLE_DEVICES=4,5,6,7 python ./evaluation/eval_seg.py \
    --image-size 256 \
    --gpt-model GPT-XL \
    --eval-jsonl-path /data/dengjiru/data/LMG_valdata_1216/jsonl \
    --selected_dataset "ade20k" \
    --vq-ckpt /data/dengjiru/project/LMG_1215_vqencode/pretrained_models/vq_ds16_t2i.pt \
    --gpt-ckpt "/data/dengjiru/project/LMG_1215_patchemb/results/clu_1217-0119-sa1b|cocostuff|ade20k-GPT-XL/36_0123358.pt" \
    --output-dir "/data/dengjiru/project/LMG_1215_patchemb/results/clu_1217-0119-sa1b|cocostuff|ade20k-GPT-XL" \
    --batch-size 40 \

