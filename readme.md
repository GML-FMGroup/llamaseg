# LlamaSeg: Image Segmentation via Autoregressive Mask Generation
**[Paper](https://arxiv.org/abs/2505.19422) | [Dataset](https://huggingface.co/datasets/GML-FMGroup/LlamaSeg)**

This repository hosts the official implementation of **LlamaSeg**, an image segmentation method based on autoregressive mask generation. We also introduce a data annotation pipeline.

---

## 1. Installation

1. Clone the repository and navigate into it:
   ```bash
   git clone https://github.com/GML-FMGroup/LlamaSeg.git
   cd LlamaSeg

2. Create a Conda environment:

   ```bash
   conda create -n llamaseg python=3.10 -y
   conda activate llamaseg
   ```

3. Install PyTorch and Torchvision matching your CUDA version.
   For example, using PyTorch 2.1.2 with CUDA 12.1:

   ```bash
   pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 -f https://download.pytorch.org/whl/torch_stable.html
   ```

4. Install other dependencies:

   ```bash
   pip install -r requirements.txt
   ```

---

## 2. Download and Organize Datasets

### 2.1 Existing Datasets

Download the following datasets: 
- Semantic segmentation datasets: [ADE20K](http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip), [COCO-Stuff](http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip)
- Referring segmentation datasets: [refCOCO](https://web.archive.org/web/20220413011718/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco.zip), [refCOCO+](https://web.archive.org/web/20220413011656/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcoco+.zip), [refCOCOg](https://web.archive.org/web/20220413012904/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refcocog.zip), [refCLEF](https://web.archive.org/web/20220413011817/https://bvisionweb1.cs.unc.edu/licheng/referit/data/refclef.zip)
- Open-vocabulary semantic segmentation datasets: [PC459/PC59](https://cs.stanford.edu/~roozbeh/pascal-context/#download), [PAS20](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/#data)


Organize them as below:

```text
Dataset
├── Exist_dataset
│   ├── ade20k
│   │   ├── annotations
│   │   └── images
│   ├── coco
│   │   └── train2017
│   │       ├── 000000000009.jpg
│   │       └── ...
│   ├── cocostuff
│   │   └── train2017
│   │       ├── 000000000009.png
│   │       └── ...
│   ├── refer_seg
│   │   ├── images
│   │   │   ├── saiapr_tc-12
│   │   │   └── mscoco
│   │   │       └── images
│   │   │           └── train2014
│   │   ├── refclef
│   │   ├── refcoco
│   │   ├── refcoco+
│   │   └── refcocog
│   └── VOCdevkit
│       ├── VOC2010
│       └── VOC2012
```

> **Note:** Before running any scripts, update all path variables in the scripts to point to these directories.

### 2.2 Extract Train & Eval Data

Run data extraction scripts:

```bash
bash utils/extract_data.sh
bash utils/extract_ov_data.sh
```

After extraction, the directory should look like:

```text
Dataset
├── Train_data
│   ├── jsonl
│   │   ├── ade20k.jsonl
│   │   └── ...
│   ├── original_image
│   │   └── refclef
│   │       ├── 25.jpg
│   │       └── ...
│   └── original_mask
│       ├── ade20k
│       ├── cocostuff
│       ├── refcoco
│       ├── refcoco+
│       ├── refcocog
│       └── refclef
└── Eval_data
    ├── jsonl
    │   ├── ade20k.jsonl
    │   ├── cocostuff.jsonl
    │   ├── refcoco.jsonl
    │   ├── refcoco+.jsonl
    │   ├── refcocog.jsonl
    │   ├── pc459.jsonl
    │   ├── pc59.jsonl
    │   └── pas20.jsonl
    └── original_mask
        ├── ade20k
        ├── cocostuff
        ├── refcoco
        ├── refcoco+
        ├── refcocog
        ├── pc459
        └── pas20
```

### 2.3 SA-1B Dataset Preparation

1. Download raw SA-1B images (Download from the [official website](https://ai.facebook.com/datasets/segment-anything/) or [OpenDataLab](https://opendatalab.com/OpenDataLab/SA-1B)) and place required `.jpg` files in `Dataset/original_image/sa/` by filtering names listed in `utils/sa_images.csv`.
2. Download the [annotated masks](https://huggingface.co/datasets/GML-FMGroup/LlamaSeg) and organize them into the following directory structure

```text
Dataset
└── Annotated_sa1b_data
    ├── sa_000000
    │   ├── sa_5265.json
    │   └── ...
    ├── sa_000001
    └── ...
```

3. Organize SA-1B data:

```bash
bash utils/organize_sa1b_data.sh
```

Final layout:

```text
Dataset
├── Train_data
│   ├── jsonl
│   │   ├── ade20k.jsonl
│   │   ├── ...
│   │   ├── sa_000000.jsonl
│   │   ├── sa_000001.jsonl
│   │   └── ...
│   ├── original_image
│   │   ├── refclef
│   │   └── sa
│   │       ├── sa_5265.jpg
│   │       └── ...
│   └── original_mask
│       ├── ade20k
│       ├── ...
│       └── sa
│           ├── sa_5265_sea.png
│           └── ...
```

---

## 3. Model Download

1. **[SigLIP2](https://huggingface.co/google/siglip2-large-patch16-256) (256×256):**

   ```bash
   huggingface-cli download --resume-download google/siglip2-large-patch16-256 --local-dir path_to_model_save_dir
   ```

2. **[VQGAN](https://huggingface.co/peizesun/llamagen_t2i/resolve/main/vq_ds16_t2i.pt):**

   ```bash
   wget https://huggingface.co/peizesun/llamagen_t2i/resolve/main/vq_ds16_t2i.pt
   ```

3. **[Janus Pro](https://huggingface.co/deepseek-ai/Janus-Pro-1B):**

   ```bash
   huggingface-cli download --resume-download deepseek-ai/Janus-Pro-1B --local-dir path_to_model_save_dir
   ```

---

## 4. Training

> Update model and data paths in scripts before running.

### 4.1 LlamaSeg (Parameter Random Init)

* Pretrain on SA and referring datasets:

  ```bash
  cd LlamaSeg
  bash pretrain.sh
  ```

* Fine-tune on semantic or referring segmentation data:

  ```bash
  bash sft.sh
  ```

### 4.2 JanusSeg (Janus Pro)

* Pretrain:

  ```bash
  cd JanusSeg
  bash pretrain.sh
  ```

* Fine-tune:

  ```bash
  bash sft.sh
  ```

---

## 5. Evaluation

### 5.1 LlamaSeg

```bash
cd LlamaSeg
bash eval/eval.sh
```

### 5.2 JanusSeg

```bash
cd JanusSeg
bash eval/eval.sh
```

---

## Citation

If our work helps your research, please cite:

```bibtex
@article{deng2025llamaseg,
  title={LlamaSeg: Image Segmentation via Autoregressive Mask Generation},
  author={Deng, Jiru and Weng, Tengjin and Yang, Tianyu and Luo, Wenhan and Li, Zhiheng and Jiang, Wenhao},
  journal={arXiv preprint arXiv:2505.19422},
  year={2025}
}
```

## Acknowledgments

This repository benefits from the excellent work of **[LlamaGen](https://github.com/FoundationVision/LlamaGen)**, **[Janus](https://github.com/deepseek-ai/Janus)**, **[SigLIP2](https://arxiv.org/abs/2502.14786)**, **[Qwen2-VL](https://github.com/QwenLM/Qwen2-VL)**, **[SAM](https://github.com/facebookresearch/segment-anything)**, and **[LISA](https://github.com/dvlab-research/LISA)**.
