<div align="center">

# Propose and Rectify (PAR)
### A Forensics-Driven MLLM Framework for Image Manipulation Localization

**Keyang Zhang<sup>1</sup>, Chenqi Kong<sup>2</sup>, Hui Liu<sup>1</sup>, Bo Ding<sup>1</sup>, Xinghao Jiang<sup>3</sup>, Haoliang Li<sup>1</sup>**

<sup>1</sup>City University of Hong Kong &nbsp;&nbsp; <sup>2</sup>Nanyang Technological University &nbsp;&nbsp; <sup>3</sup>Shanghai Jiao Tong University

[![IEEE TIFS 2026](https://img.shields.io/badge/IEEE%20TIFS-2026-00629B.svg)](https://ieeexplore.ieee.org/abstract/document/11456196)
[![arXiv](https://img.shields.io/badge/arXiv-2508.17976-b31b1b.svg)](https://arxiv.org/abs/2508.17976)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PAR--7B-yellow.svg)](https://huggingface.co/jacksonzky/PAR-7B)
[![Python](https://img.shields.io/badge/Python-%3E%3D3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Research%20Only-green.svg)](#license--acknowledgment)

</div>

---

## 📣 News
- **[2026.12]** Released the full merged-LoRA pretrained checkpoint on Hugging Face ([`jacksonzky/PAR-7B`](https://huggingface.co/jacksonzky/PAR-7B)) together with standalone single-GPU inference and evaluation (`inference.py`).
- **[2026.03]** Our paper is published in **IEEE Transactions on Information Forensics and Security (IEEE TIFS)** ([IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11456196)).
- **[2025.08]** Released the preprint on [arXiv:2508.17976](https://arxiv.org/abs/2508.17976) and the official implementation.

---

## 🔍 Overview

**Propose and Rectify (PAR)** is a two-stage forensics-driven Multimodal Large Language Model (MLLM) framework that bridges high-level semantic reasoning with low-level forensic evidence for robust image manipulation detection and pixel-level localization:

1. **Proposal Stage:** A forensic-adapted 7B MLLM leverages world knowledge and contextual reasoning to generate an initial authenticity judgment (`[CLS]`, denoted `<ANL>` in the paper) and localization proposal (`[SEG]`).
2. **Rectification Stage:** A multi-scale **Forensics Rectification Branch** integrates specialized forensic cues (**SRM**, **Sobel**, **Bayar**, and **Noiseprint++**) to validate and refine the MLLM proposals.
3. **Enhanced Segmentation:** Forensic features are injected into **SAM ViT-H** image embeddings to overcome semantic bias and delineate fine-grained manipulation boundaries.

---

## 📦 Model Zoo

| Model | Backbone | Training Data | Format | Download |
| :--- | :--- | :--- | :--- | :---: |
| **PAR-7B** | LLaVA / LISA-7B + SAM ViT-H | CASIAv2 (Aug) | Merged LoRA (`r=8, α=16`), `bf16` safetensors | [🤗 jacksonzky/PAR-7B](https://huggingface.co/jacksonzky/PAR-7B) |

---

## ⚙️ Installation

```bash
git clone https://github.com/JacksonZKY/Propose-Rectify.git
cd Propose-Rectify

conda create -n par python=3.10 -y
conda activate par
pip install -r requirements.txt
```

---

## 🚀 Inference & Evaluation

Use the standalone single-GPU script `inference.py` (no DeepSpeed required) to run the published Hugging Face checkpoint directly.

### 1. Single-Image Inference
```bash
python inference.py \
  --model_path jacksonzky/PAR-7B \
  --image /path/to/image.jpg \
  --noiseprint /path/to/image_np++.png \
  --threshold 0.5 \
  --output_dir ./outputs
```
Outputs saved to `./outputs`:
- `<name>_mask.png` — binary manipulation mask (`0` / `255`) at `--threshold`
- `<name>_prob.png` — pixel-level probability map (`0`–`255`)
- `predictions.json` — image-level authenticity prediction and probabilities

### 2. Batch Directory Inference
```bash
python inference.py \
  --model_path jacksonzky/PAR-7B \
  --image_dir /path/to/images \
  --noiseprint_dir /path/to/noiseprints \
  --threshold 0.5 \
  --output_dir ./outputs
```

### 3. Dataset Evaluation (CSV)
Prepare a CSV with header `image_path,mask_path[,noiseprint_path]` (use `None` or empty `mask_path` for authentic images):
```bash
python inference.py \
  --model_path jacksonzky/PAR-7B \
  --csv_path /path/to/test.csv \
  --noiseprint_dir /path/to/noiseprints \
  --eval \
  --threshold 0.5 \
  --output_dir ./outputs
```
This deterministically computes **Image Accuracy**, **Image F1**, **Pixel F1**, **Pixel gIoU**, and **Pixel cIoU**, saving the summary to `./outputs/metrics.json`.

> [!NOTE]
> - **CLIP Vision Tower:** `openai/clip-vit-large-patch14` is downloaded automatically at runtime (not duplicated inside the checkpoint shards).
> - **Noiseprint++ Maps:** For paper-grade results, extract Noiseprint++ residual maps using [TruFor](https://github.com/grip-unina/TruFor) and pass them via `--noiseprint` / `--noiseprint_dir` (or as the 3rd CSV column). If omitted, `inference.py` logs a warning and falls back to a zero map.

---

## 🏋️ Training

Multi-GPU training uses DeepSpeed (see `run.sh` for the full reference configuration):

```bash
deepspeed --master_port=12345 train.py \
  --version="xinlai/LISA-7B-v1-explanatory" \
  --vision_pretrained=/path/to/sam_vit_h_4b8939.pth \
  --dataset_dir=/path/to/train.csv \
  --val_dataset=/path/to/val.csv \
  --precision="bf16" \
  --batch_size=4 \
  --epochs=20 \
  --steps_per_epoch=100 \
  --lr=5e-5 \
  --lora_r=8 \
  --lora_alpha=16 \
  --exp_name="PAR"
```

---

## 📁 Project Structure

```text
Propose-Rectify/
├── model/
│   ├── PAR.py                 # Core Propose-and-Rectify architecture
│   ├── forensics_model/       # SRM/Sobel/Bayar/Noiseprint branch & refinement modules
│   ├── llava/                 # LLaVA MLLM components
│   └── segment_anything/      # SAM ViT-H encoder & mask decoder
├── utils/
│   ├── forensics_dataset.py   # Training/validation dataset loader
│   ├── batch_sampler.py       # Class-balanced distributed sampler
│   └── utils.py               # Token & metric utilities
├── inference.py               # Standalone single-GPU inference & evaluation entry
├── train.py                   # Multi-GPU DeepSpeed training entry
├── run.sh                     # Example training launch script
└── requirements.txt           # Python dependencies
```

---

## 📝 Citation

If you find this work helpful in your research, please consider citing:

```bibtex
@article{zhang2026propose,
  author={Zhang, Keyang and Kong, Chenqi and Liu, Hui and Ding, Bo and Jiang, Xinghao and Li, Haoliang},
  journal={IEEE Transactions on Information Forensics and Security},
  title={Propose and Rectify: A Forensics-Driven MLLM Framework for Image Manipulation Localization},
  year={2026},
  volume={21},
  pages={3396-3409},
  doi={10.1109/TIFS.2026.3677584}
}
```

---

## 📜 License & Acknowledgment

- This project is built upon and inherits from [LLaVA](https://github.com/haotian-liu/LLaVA), [LISA](https://github.com/dvlab-research/LISA), and [SAM](https://github.com/facebookresearch/segment-anything).
- The code and pretrained weights are released for **academic research purposes** and must comply with the upstream LLaVA, LISA, LLaMA-2 Community License, and SAM (Apache-2.0) licenses.
