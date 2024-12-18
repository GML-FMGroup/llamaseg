### LlamaSeg_PatchEmbedding是采用Patch Embedding对输入图像进行编码
### LlamaSeg_CQ_Encode_Image是采用VQVAE对输入图像进行编码

### 代码：
- 训练核心代码：autoregressive/train/train_segment.py
- Llama模型代码：autoregressive.models.gpt_segment_vqencode.py 或gpt_segment_patchemb_1dRoPE.py
- 推理核心代码：autoregressive/sample/sample_seg.py
- VQVAE代码：tokenizer.tokenizer_image.vq_model

### 模型结构
![模型结构](model_arch.png)

### 相关项目：

- LISA: Reasoning Segmentation via Large Language Model( https://github.com/dvlab-research/LISA)
- Llamagen (https://github.com/FoundationVision/LlamaGen)

