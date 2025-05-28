# Data Annotation Pipeline

This README describes the steps to run the data annotation pipeline for our segmentation project. Follow each section in order to install dependencies, download required data and models, and generate annotation outputs.

---

## Table of Contents

1. [Prerequisites](#prerequisites)  
2. [Installation](#installation)  
3. [Download SA-1B Dataset](#download-sa-1b-dataset)  
   1. [Login to OpenDataLab](#login-to-opendatalab)  
   2. [Configure and Download](#configure-and-download)  
   3. [Unpack Images](#unpack-images)  
4. [Download Qwen2-VL Model](#download-qwen2-vl-model)  
5. [Label Data Generation](#label-data-generation)  
   1. [Generate Captions / Labels](#generate-captions--labels)  
   2. [Generate Box Data (GroundingDINO)](#generate-box-data-groundingdino)  
   3. [Filter GroundingDINO Results](#filter-groundingdino-results)  
6. [Referring Segmentation Data Generation](#referring-segmentation-data-generation)  
   1. [Generate Referring Descriptions](#generate-referring-descriptions)  
   2. [Filter Referring Results](#filter-referring-results)  
7. [Reasoning Segmentation Data Generation](#reasoning-segmentation-data-generation)  
   1. [Generate Reasoning Descriptions](#generate-reasoning-descriptions)  

---

## Prerequisites

- **OS:** Linux (tested on Ubuntu 20.04+)  
- **Python:** ≥ 3.10  
- **Tools:**  
  - `bash`  
  - `pip`  
  - `huggingface-cli`  

---

## Installation

```bash
# Navigate into project root
cd LlamaSeg/

# Install Python dependencies for the data annotation pipeline
pip install -r data_annotation_pipeline/requirements.txt
````

---

## Download SA-1B Dataset

We provide a script to download [SA-1B](https://ai.meta.com/datasets/segment-anything/) data from [OpenDataLab]([https://opendatalab.com](https://opendatalab.com/OpenDataLab/SA-1B)). You must register an account on OpenDataLab and obtain your Access Key (AK) / Secret Key (SK) first.

### 2.1 Login to OpenDataLab

```bash
# Authenticate with your AK/SK
openxlab login
# You will be prompted to enter your Access Key and Secret Key.
```

### 2.2 Configure and Download

1. Open and edit the download script:

   ```bash
   # Change directory
   cd data_annotation_pipeline/1_label_data/

   # Open in your favorite editor
   vi download_from_opendatalab.sh
   ```

2. Modify the following variables in `download_from_opendatalab.sh`:

   * `SAVE_PATH`: where to store the downloaded `.tar` files
   * `SA_START_NUMBER` / `SA_END_NUMBER`: the numeric range of SA-1B archive files

3. Run the download:

   ```bash
   bash download_from_opendatalab.sh
   ```

### 2.3 Unpack Images

Edit `untar_images.sh` to set:

* `TAR_PATH`: directory containing the `.tar` files
* `IMAGE_ROOT_PATH`: directory where images should be extracted

Then run:

```bash
bash untar_images.sh
```

---

## Download Qwen2-VL Model

We use the **[Qwen2-VL-72B-Instruct-GPTQ-Int4](https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int4)** model by default. Using a smaller model may reduce caption quality.

```bash
huggingface-cli download \
  --resume-download \
  Qwen/Qwen2-VL-72B-Instruct-GPTQ-Int4 \
  --local-dir /path/to/model_save_dir
```

---

## Label Data Generation

*All scripts below assume you have set the correct configurations and paths inside each `.sh` script.*

### 4.1 Generate Labels

```bash
# Generate text captions for each image
bash generate_labels.sh
```

### 4.2 Generate Box Data ([GroundingDINO](https://github.com/IDEA-Research/GroundingDINO))

```bash
# Produce object detection boxes using GroundingDINO
bash generate_box_data.sh
```

### 4.3 Filter GroundingDINO Results

```bash
# Filter and clean up the raw detection outputs
bash filter_groundingdino_results.sh
```

---

## Referring Segmentation Data Generation

### 5.1 Generate Referring Descriptions

```bash
# Create referring-expression annotations
bash generate_referring_data.sh
```

### 5.2 Filter Referring Results

```bash
# Clean up referring segmentation outputs
bash filter_referring_results.sh
```

---

## Reasoning Segmentation Data Generation

### 6.1 Generate Reasoning Descriptions

```bash
# Produce reasoning-based segmentation annotations
bash generate_reasoning_data.sh
```

---
