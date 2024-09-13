train_2gpu.sh用于训练，核心代码是autoregressive/train/train_segment.py

inference.sh用于推理，核心代码是autoregressive/sample/sample_seg.py

gpt的代码是autoregressive.models.seg_gpt

vqvae的代码是tokenizer.tokenizer_image.vq_model


相关项目：

- LISA: Reasoning Segmentation via Large Language Model( https://github.com/dvlab-research/LISA)
- Llamagen (https://github.com/FoundationVision/LlamaGen)

