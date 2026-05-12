# CS5590 Milestone 3 — Financial Sentiment LM with LoRA Adaptation

## Project Overview

This project trains a small Transformer language model from scratch on financial text (Financial PhraseBank), then applies **LoRA (Low-Rank Adaptation)** via the `peft` library to fine-tune the model for **financial sentiment classification** (positive / neutral / negative). We compare the base pretrained model against the LoRA-adapted model using accuracy, macro F1, and per-class metrics on a held-out test set.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── code/
│   ├── training/
│   │   ├── train_pretrain.py        # Pretraining loop (from M2)
│   │   ├── dataset.py               # Dataset + DataLoader
│   │   └── model.py                 # Transformer model definition
│   ├── adaptation/
│   │   ├── train_lora.py            # LoRA fine-tuning with PEFT
│   │   └── lora_config.py           # LoRA hyperparameter config
│   └── evaluation/
│       ├── evaluate_base.py         # Evaluate base model on test set
│       ├── evaluate_lora.py         # Evaluate LoRA model on test set
│       └── generate_plots.py        # Produce result plots/tables
├── data/
│   └── data.csv                     # Financial PhraseBank CSV
├── results/
│   ├── metrics/
│   │   ├── base_results.json
│   │   └── lora_results.json
│   ├── plots/
│   │   ├── loss_curve.png
│   │   └── comparison_bar.png
│   ├── sample_outputs/
│   │   └── prediction_examples.txt
│   └── logs/
│       ├── pretrain_log.txt
│       └── lora_train_log.txt
└── paper.pdf                        # Conference-style paper (submit separately)
```

---

## Environment Setup

**Python:** 3.10+  
**Hardware:** CPU works; GPU recommended for LoRA fine-tuning.

```bash
pip install -r requirements.txt
```

`requirements.txt` installs: `torch`, `tokenizers`, `transformers`, `peft`, `datasets`, `scikit-learn`, `matplotlib`, `numpy`, `pandas`

---

## Run Commands

### 1. Pretrain the base model

```bash
python code/training/train_pretrain.py \
    --data_path data/data.csv \
    --output_dir results/logs \
    --epochs 10 \
    --lr 1e-3 \
    --batch_size 32 \
    --seed 42
```

Saves `results/logs/pretrained_model.pt` and `results/logs/pretrain_log.txt`.

### 2. Evaluate base model (classification probe)

```bash
python code/evaluation/evaluate_base.py \
    --model_path results/logs/pretrained_model.pt \
    --data_path data/data.csv \
    --output results/metrics/base_results.json
```

### 3. Fine-tune with LoRA

```bash
python code/adaptation/train_lora.py \
    --base_model_path results/logs/pretrained_model.pt \
    --data_path data/data.csv \
    --output_dir results/logs \
    --epochs 5 \
    --lr 2e-4 \
    --seed 42
```

Saves `results/logs/lora_model/` and `results/logs/lora_train_log.txt`.

### 4. Evaluate LoRA model

```bash
python code/evaluation/evaluate_lora.py \
    --base_model_path results/logs/pretrained_model.pt \
    --lora_path results/logs/lora_model \
    --data_path data/data.csv \
    --output results/metrics/lora_results.json
```

### 5. Generate plots and comparison table

```bash
python code/evaluation/generate_plots.py \
    --base_results results/metrics/base_results.json \
    --lora_results results/metrics/lora_results.json \
    --output_dir results/plots
```

---

## Outputs and Artifacts

| Artifact | Location |
|---|---|
| Pretrained model checkpoint | `results/logs/pretrained_model.pt` |
| LoRA adapter weights | `results/logs/lora_model/` |
| Base model metrics | `results/metrics/base_results.json` |
| LoRA model metrics | `results/metrics/lora_results.json` |
| Loss curve plot | `results/plots/loss_curve.png` |
| Comparison bar chart | `results/plots/comparison_bar.png` |
| Sample predictions | `results/sample_outputs/prediction_examples.txt` |
| Training logs | `results/logs/pretrain_log.txt`, `lora_train_log.txt` |

---

## Hardware Notes

- Pretraining on CPU: ~5–10 min for 10 epochs on Financial PhraseBank (~13k sentences).
- LoRA fine-tuning on CPU: ~3–5 min for 5 epochs.
- All experiments were run on a single machine (CPU). No GPU is required, but will significantly speed things up.

---

## Reproducing the Demo

To run a single end-to-end demo from data → pretrain → LoRA → evaluation:

```bash
bash run_all.sh
```

(See `run_all.sh` in the repo root.)

---

## Random Seeds

All scripts accept `--seed` (default: 42). Seeds are set via:
```python
import random, numpy as np, torch
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
```
