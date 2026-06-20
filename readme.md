# LlamaSeg: Image Segmentation via Autoregressive Mask Generation

**Accepted by ECCV 2026.**

**[Paper](https://arxiv.org/abs/2505.19422) | [Dataset](https://huggingface.co/datasets/GML-FMGroup/LlamaSeg)**

This repository contains the official implementation of **LlamaSeg**, an image segmentation framework that formulates mask prediction as autoregressive mask generation. It includes:

- **LlamaSeg**, trained from randomly initialized autoregressive segmentation models.
- **JanusSeg**, built on Janus-Pro with LoRA fine-tuning.
- A **data annotation pipeline** for producing label, referring-expression, and reasoning segmentation annotations.

## News

- **2026-06-20:** LlamaSeg was accepted by **ECCV 2026**.

## Repository Layout

```text
segmentation-with-gpt/
|-- LlamaSeg/                    # LlamaSeg training and inference code
|-- JanusSeg/                    # Janus-Pro based segmentation code
|-- data_annotation_pipeline/    # SA-1B annotation pipeline
|-- utils/                       # Dataset conversion and organization scripts
|-- requirements.txt             # Main Python dependencies
|-- readme.md                    # Project documentation
`-- LICENSE
```

## Installation

The code is tested with Python 3.10 and Linux-style shell scripts.

```bash
git clone https://github.com/GML-FMGroup/segmentation-with-gpt.git
cd segmentation-with-gpt

conda create -n llamaseg python=3.10 -y
conda activate llamaseg

# Install PyTorch for your CUDA version. Example for CUDA 12.1:
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Some optional components require extra packages:

- GroundingDINO is required by `data_annotation_pipeline/1_label_data/generate_box_by_groundingdino.py`.
- OpenDataLab downloads require `openxlab login`.
- Large Qwen2-VL/Janus checkpoints require enough GPU memory and Hugging Face access.

## Data Preparation

### Existing Segmentation Datasets

Download the required source datasets:

- Semantic segmentation: [ADE20K](http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip), [COCO-Stuff](http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip)
- Referring segmentation: [refCOCO](https://web.archive.org/web/20220413011718/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip), [refCOCO+](https://web.archive.org/web/20220413011656/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco+.zip), [refCOCOg](https://web.archive.org/web/20220413012904/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcocog.zip), [refCLEF](https://web.archive.org/web/20220413011817/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refclef.zip)

Expected source layout:

```text
Dataset/
`-- Exist_dataset/
    |-- ade20k/
    |   |-- annotations/
    |   `-- images/
    |-- coco/
    |   `-- train2017/
    |-- cocostuff/
    |   `-- train2017/
    `-- refer_seg/
        |-- images/
        |   |-- saiapr_tc-12/
        |   `-- mscoco/images/train2014/
        |-- refclef/
        |-- refcoco/
        |-- refcoco+/
        `-- refcocog/
```

Before extracting data, edit paths in `utils/extract_exist_data.sh`.

```bash
cd utils
bash extract_exist_data.sh
```

The organized training data should follow this layout:

```text
Dataset/
`-- Training_data/
    |-- jsonl_train/
    |   |-- ade20k.jsonl
    |   |-- cocostuff.jsonl
    |   `-- refcoco.jsonl
    |-- original_image/
    |   `-- refclef/
    `-- original_mask/
        |-- ade20k/
        |-- cocostuff/
        |-- refcoco/
        |-- refcoco+/
        |-- refcocog/
        `-- refclef/
```

### SA-1B Data

1. Download SA-1B images from the [Segment Anything dataset page](https://ai.facebook.com/datasets/segment-anything/) or [OpenDataLab](https://opendatalab.com/OpenDataLab/SA-1B).
2. Download the annotated masks from the [LlamaSeg dataset page](https://huggingface.co/datasets/GML-FMGroup/LlamaSeg).
3. Organize the annotations like this:

```text
Dataset/
`-- Annotated_sa1b_data/
    |-- sa_000000/
    |   |-- sa_5265.json
    |   `-- ...
    |-- sa_000001/
    `-- ...
```

Then edit paths in `utils/organize_sa1b_data.sh` and run:

```bash
cd utils
bash organize_sa1b_data.sh
```

## Path Configuration

Before training, update dataset roots in both files:

- `LlamaSeg/dataset/dataset_utils.py`
- `JanusSeg/dataset/dataset_utils.py`

Set these variables to your local dataset directories:

```python
exist_image_data_root_path = "path_to_exist_dataset"
exist_train_data_root_path = "path_to_train_dataset"
sa_image_data_root_path = "path_to_sa_dataset"
```

Also edit the placeholder paths in the training and inference shell scripts before running them.

## Model Preparation

Download the required model checkpoints:

```bash
# SigLIP2 image/text encoder
huggingface-cli download google/siglip2-large-patch16-256 \
  --local-dir /path/to/models/siglip2-large-patch16-256

# VQGAN checkpoint
wget https://huggingface.co/peizesun/llamagen_t2i/resolve/main/vq_ds16_t2i.pt \
  -O /path/to/models/vq_ds16_t2i.pt

# Janus-Pro base model
huggingface-cli download deepseek-ai/Janus-Pro-1B \
  --local-dir /path/to/models/Janus-Pro-1B
```

## Training

All shell scripts now resolve their own directory, so they can be launched from either the repository root or the module directory. Replace placeholder paths before running.

### LlamaSeg

```bash
bash LlamaSeg/pretrain.sh
bash LlamaSeg/sft.sh
```

Important arguments:

- `--vq_ckpt`: path to `vq_ds16_t2i.pt`
- `--data_path`: organized training data root
- `--clip_model_path`: Hugging Face model name or local SigLIP/CLIP directory
- `--selected_dataset`: pipe-separated dataset names, such as `sa|refcoco|refcoco+|refcocog|refclef`

### JanusSeg

```bash
bash JanusSeg/pretrain.sh
bash JanusSeg/sft.sh
```

Important arguments:

- `--data_path`: organized training data root
- `--pretrained_model`: Hugging Face model name or local Janus-Pro directory
- `--sft_checkpoint_from_pretrain`: LoRA checkpoint produced by pretraining
- `--selected_dataset`: pipe-separated dataset names, such as `ade20k|cocostuff`

## Inference

### LlamaSeg Single-Image Inference

Edit `LlamaSeg/seg.sh`, then run:

```bash
bash LlamaSeg/seg.sh
```

Or call the Python entry directly:

```bash
cd LlamaSeg
python autoregressive/sample/seg.py \
  --image_path /path/to/image.jpg \
  --input_text "Segment the sky in the image." \
  --clip_model_name SigLIP \
  --clip_model_path /path/to/siglip2-large-patch16-256 \
  --vq_ckpt /path/to/vq_ds16_t2i.pt \
  --llama_model Llama_B \
  --llama_type sft \
  --llama_ckpt /path/to/llamaseg_checkpoint.pt \
  --output_dir ./vis_output
```

### LlamaSeg Batch Inference and Benchmark

```bash
cd LlamaSeg
python autoregressive/sample/batch_seg.py \
  --jsonl_path /path/to/eval.jsonl \
  --dataset ade20k \
  --image_root /path/to/images \
  --llama_ckpt /path/to/llamaseg_checkpoint.pt \
  --vq_ckpt /path/to/vq_ds16_t2i.pt \
  --output_dir ./vis_output_batch

python autoregressive/sample/benchmark_efficiency.py \
  --jsonl_path /path/to/eval.jsonl \
  --dataset ade20k \
  --image_root /path/to/images \
  --llama_ckpt /path/to/llamaseg_checkpoint.pt \
  --vq_ckpt /path/to/vq_ds16_t2i.pt
```

### JanusSeg Inference

Edit `JanusSeg/seg.sh`, then run:

```bash
bash JanusSeg/seg.sh
```

Or call the Python entry directly:

```bash
cd JanusSeg
python seg.py \
  --base_model_path /path/to/Janus-Pro-1B \
  --checkpoint_path /path/to/janusseg_lora_checkpoint \
  --image_path /path/to/image.jpg \
  --text "Segment the sky in the image." \
  --output_dir ./seg_output
```

## Data Annotation Pipeline

The annotation pipeline is under `data_annotation_pipeline/`:

```text
data_annotation_pipeline/
|-- 1_label_data/       # Qwen label generation, GroundingDINO boxes, mask filtering
|-- 2_referring_data/   # Referring-expression generation and filtering
`-- 3_reasoning_data/   # Reasoning-expression generation
```

Install the additional dependencies:

```bash
pip install -r data_annotation_pipeline/requirements.txt
```

See `data_annotation_pipeline/readme.md` for step-by-step commands. Each `.sh` file contains placeholder paths that must be edited before use.

## Verification

A lightweight repository sanity check can be run without downloading models:

```bash
python -m py_compile $(find . -name "*.py" -not -path "*/__pycache__/*")
```

Full training and inference require the datasets and checkpoints described above.

## Citation

If this work helps your research, please cite:

```bibtex
@article{deng2025llamaseg,
  title={LlamaSeg: Image Segmentation via Autoregressive Mask Generation},
  author={Deng, Jiru and Weng, Tengjin and Yang, Tianyu and Luo, Wenhan and Li, Zhiheng and Jiang, Wenhao},
  journal={arXiv preprint arXiv:2505.19422},
  year={2025}
}
```

## Acknowledgments

This repository builds on excellent open-source projects including [LlamaGen](https://github.com/FoundationVision/LlamaGen), [Janus](https://github.com/deepseek-ai/Janus), [SigLIP2](https://arxiv.org/abs/2502.14786), [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL), [SAM](https://github.com/facebookresearch/segment-anything), and [LISA](https://github.com/dvlab-research/LISA).
