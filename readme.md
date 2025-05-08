### 训练代码说明
- LlamaSeg文件夹：改自LlamaGen，参数随机初始化的Llama
- Janus：MLLM的代码，用Janus Pro 1B/7B训练

### 1、数据整理，一共四个文件夹
- LlamaSeg_exist_dataset: 现有数据集的原始图片目录
- LlamaSeg_train_0119: 整理后的训练数据，包括mask图片和jsonl数据；另外有refclef数据集的原始图片，因为原始的目录有多层嵌套，因此提取出来集中放在general_dataset/original_image下
- LlamaSeg_val_and_test_0226：验证集和测试集的mask图片和jsonl数据
- SA1B: SA1B的图片和mask目录，需要将所有压缩包解压到该目录下，代码会自动处理不同批次的数据所在的文件夹。目录层级： ![SA-1B数据目录](images/sa1b.png)

### 2、LlamaSeg 运行
- 下载LlamaGen的VQGAN权重vq_ds16_t2i.pt  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt
- 下载256或384分辨率的SigLIP2。HF地址: google/siglip2-large-patch16-256 或 google/siglip2-large-patch16-384
- 在LlamaSeg/dataset/dataset_utils.py内：
  exist_image_data_root_path指向LlamaSeg_exist_dataset
  exist_train_data_root_path指向LlamaSeg_train_0119
  sa_image_data_root_path指向SA1B文件夹
- pip install -r requirements.txt
- 先预训练，再对各个分割任务微调。对于预训练，目前需要Llama_H(1.5B)+256分辨率的结果.修改pretrain.sh的参数：
  vq_ckpt指向VQGAN
  data_path指向LlamaSeg_train_0119
  val_data_path指向LlamaSeg_val_and_test_0226。
```
# train.sh
cd LlamaSeg
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun \
--nnodes=1 --nproc_per_node=4 --node_rank=0 \
--master_addr=127.0.0.1 --master_port=12454 \
autoregressive/train/train.py \
    --vq_ckpt vq_ds16_t2i.pt \
    --data_path LlamaSeg_train_0119 \
    --val_data_path LlamaSeg_val_and_test_0226 \
    --llama_model Llama_H \
    --llama_type pretrain \
    --image_size 256 \
    --text_token_num 80 \
    --text_feature_dim 1024 \
    --image_feature_dim 1024 \
    --clip_model_name SigLIP \
    --clip_model_path google/siglip2-large-patch16-256 \
    --selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \
    --num_workers 4 \
    --batch_size 8 \
    --epochs 4 \
    --lr 2e-4 \
    --weight_decay 5e-2 \
    --beta2 0.95 \
    --log_every 100 \
    --ckpt_every_step 10000 
```

- 对semantic任务和referring任务微调，另外指定sft_checkpoint_from_pretrain为预训练的pt文件。
  semantic任务要修改selected_dataset为"ade20k|cocostuff"
  referring任务要修改selected_dataset为"refcoco|refcoco+|refcocog|refclef"
  微调的必要配置参数：
```
    --llama_type sft \
    --epochs 20 \
    --lr 1e-4 \
    --beta2 0.99 \
    --weight_decay 0 \
    --lr_scheduler "cosine" \
    --sft_checkpoint_from_pretrain "预训练权重路径.pt" \

    --selected_dataset "ade20k|cocostuff" \   # 语义分割任务
    # or
    --selected_dataset "refcoco|refcoco+|refcocog|refclef" \   # referring分割任务
```



### 模型结构
![模型结构](images/model_arch.png)


### 相关项目：
- LISA: Reasoning Segmentation via Large Language Model (https://github.com/dvlab-research/LISA)
- Llamagen (https://github.com/FoundationVision/LlamaGen)
- Janus Pro (https://github.com/deepseek-ai/Janus)

