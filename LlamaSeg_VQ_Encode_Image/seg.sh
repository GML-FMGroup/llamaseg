CUDA_VISIBLE_DEVICES=4 python autoregressive/sample/sample_seg.py \
    --vq-ckpt /data/dengjiru/project/LMG_1215_vqencode/pretrained_models/vq_ds16_t2i.pt \
    --gpt-ckpt "./results/clu_1216-2228-sa1b|cocostuff|ade20k-GPT-XL/35_0120024.pt" \
    --gpt-model GPT-XL \
    --image-size 256 \
    --img-path "/data/dengjiru/data/LMG_valdata_1216/image_code_256/ade20k/ADE_val_00000001.npy" \
    --real_mask_path "/data/dengjiru/data/LMG_valdata_1216/mask_256/ade20k/ADE_val_00000001_tree.png" \
    --text_feat_path "/data/dengjiru/data/LMG_valdata_1216/t5_text_feature/ade20k/0_3.npy" \
    --text "segment the tree in the provided image." \