ADE="ADE_val_00000005"
NPY="0_38"
OBJ="curtain"
MASK="${ADE}_${OBJ}"

# echo $MASK

CUDA_VISIBLE_DEVICES=6 python autoregressive/sample/sample_seg.py \
    --vq-ckpt /data/dengjiru/project/LMG_1215_vqencode/pretrained_models/vq_ds16_t2i.pt \
    --gpt-ckpt "./results/clu_1217-0119-sa1b|cocostuff|ade20k-GPT-XL/36_0123358.pt" \
    --gpt-model GPT-XL \
    --image-size 256 \
    --img-path /data/dengjiru/data/LMG_valdata_1216/image_256/ade20k/$ADE.jpg \
    --real_mask_path "/data/dengjiru/data/LMG_valdata_1216/mask_256/ade20k/$MASK.png" \
    --text_feat_path "/data/dengjiru/data/LMG_valdata_1216/t5_text_feature/ade20k/$NPY.npy" \
    --text "segment the $OBJ in the provided image." \