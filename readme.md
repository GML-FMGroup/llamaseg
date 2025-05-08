#### 训练代码说明
- LlamaSeg：改自LlamaGen，参数随机初始化的Llama
- Janus_Seg：MLLM的代码，用Janus Pro 1B/7B训练

### 1、数据整理，一共四个文件夹
- LlamaSeg_exist_dataset: 现有数据集的原始图片目录
- LlamaSeg_train_0119: 整理后的训练数据，包括mask图片和jsonl数据；另外有refclef数据集的原始图片
- LlamaSeg_val_and_test_0226：验证集和测试集的mask图片和jsonl数据
- SA1B: SA1B的图片和mask目录，需要将所有压缩包解压到该目录下，代码会自动处理不同批次的数据所在的文件夹。目录层级： ![SA-1B数据目录](images/sa1b.png)

### 2、LlamaSeg训练
- 下载LlamaGen的VQGAN权重vq_ds16_t2i.pt  https://huggingface.co/FoundationVision/LlamaGen/resolve/main/vq_ds16_c2i.pt
- 准备256或384分辨率的SigLIP2。HF地址: google/siglip2-large-patch16-256 或 google/siglip2-large-patch16-384
- 在LlamaSeg/dataset/dataset_utils.py内：<br>
(1)exist_image_data_root_path 指向 LlamaSeg_exist_dataset<br>
(2)exist_train_data_root_path 指向 LlamaSeg_train_0119<br>
(3)sa_image_data_root_path 指向 SA1B文件夹
- pip install -r requirements.txt
- 先预训练，再对各个分割任务微调。对于预训练，目前需要Llama_H(1.5B)+256/384分辨率的结果，train.sh的参数设置：
```
# vq_ckpt指向VQGAN
# data_path指向LlamaSeg_train_0119
# val_data_path指向LlamaSeg_val_and_test_0226

# 预训练的必要配置参数：
--llama_type pretrain \
--epochs 4 \
--lr 2e-4 \
--weight_decay 5e-2 \
--beta2 0.95 \
--selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \
```

- 对semantic任务和referring任务微调，sft.sh的参数设置：
```
# 指定sft_checkpoint_from_pretrain为预训练的pt文件
# semantic任务要修改selected_dataset为"ade20k|cocostuff"
# referring任务要修改selected_dataset为"refcoco|refcoco+|refcocog|refclef"

# 微调的必要配置参数：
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

- 对闭集+开集语义分割、referring分割的eval。运行代码是eval/eval.sh：
```
vq_ckpt: vq_ds16_t2i.pt的路径
llama_ckpt: 模型权重文件
output_dir: eval结果输出目录，可以设置为results内的训练任务的名称(比如 0507-1004-SigLIP-sft)
val_data_path: 训练集和验证集路径
selected_dataset: eval的数据集名称
```

### 3、Janus_Seg训练
- 准备Janus-Pro模型。HF地址: deepseek-ai/Janus-Pro-1B
- Janus_Seg/dataset/dataset_utils.py内同样指定数据路径：<br>
(1)exist_image_data_root_path 指向 LlamaSeg_exist_dataset<br>
(2)exist_train_data_root_path 指向 LlamaSeg_train_0119<br>
(3)sa_image_data_root_path 指向 SA1B文件夹
- pip install -r requirements.txt
- 先预训练，再对各个分割任务微调。对于预训练，目前需要1B模型的结果，train.sh的参数设置：
```
# data_path指向LlamaSeg_train_0119
# val_data_path指向LlamaSeg_val_and_test_0226
# pretrained_model指向Janus-Pro-1B路径

# 预训练的必要配置参数：
--model_type pretrain \
--epochs 4 \
--lr 2e-4 \
--beta2 0.95 \
--selected_dataset "sa|refcoco|refcoco+|refcocog|refclef" \
```

- 对semantic任务和referring任务微调，sft.sh的参数设置：
```
# 指定sft_checkpoint_from_pretrain为预训练模型的文件夹
# semantic任务要修改selected_dataset为"ade20k|cocostuff"
# referring任务要修改selected_dataset为"refcoco|refcoco+|refcocog|refclef"

# 微调的必要配置参数：
--model_type sft \
--epochs 20 \
--lr 1e-4 \
--beta2 0.99 \
--lr_scheduler cosine \
--sft_checkpoint_from_pretrain "epoch_3_step_xxx" \

--selected_dataset "ade20k|cocostuff" \   # 语义分割任务
# or
--selected_dataset "refcoco|refcoco+|refcocog|refclef" \   # referring分割任务
```

- 对闭集+开集语义分割、referring分割的eval。运行代码是eval/eval.sh：
```
lora_model_path: checkpoint所在文件夹
output_dir: eval结果输出目录，可以设置为results内的训练任务的名称
val_data_path: 训练集和验证集路径
selected_dataset: eval的数据集名称
```


### 模型结构
![模型结构](images/model_arch.png)


### 相关项目：
- LISA: Reasoning Segmentation via Large Language Model (https://github.com/dvlab-research/LISA)
- Llamagen (https://github.com/FoundationVision/LlamaGen)
- Janus Pro (https://github.com/deepseek-ai/Janus)

