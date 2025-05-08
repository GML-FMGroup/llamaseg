# #!/bin/bash

# cd Janus_Seg

# lora_model_path: checkpoint所在文件夹
# output_dir: eval结果输出目录，可以设置为results内的训练任务的名称
# val_data_path: 训练集和验证集路径
# selected_dataset: eval的数据

CUDA_VISIBLE_DEVICES=1 python ./eval/eval.py \
    --base_model_path "deepseek-ai/Janus-Pro-1B" \
    --lora_model_path "epoch_xx_step_xxx" \
    --output_dir "./eval/" \
    --val_data_path LlamaSeg_val_and_test_0226 \
    --selected_dataset "ade20k|cocostuff" \
    --batch_size 10 \
    --num_workers 4

    # referring分割
    # --selected_dataset "refcoco_val|refcoco+_val|refcocog_val|refcoco_testA|refcoco_testB|refcoco+_testA|refcoco+_testB|refcocog_test" \

    # 闭集语义分割
    # --selected_dataset "ade20k|cocostuff" \

    # 开放词汇语义分割
    # --selected_dataset "ade847|pc459|pc59|voc" \