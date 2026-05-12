import argparse
import json
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from dataset import get_clf_loaders
from model import FinancialTransformer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "adaptation"))
from train_lora import inject_lora

NUM_CLASSES = 3
LABEL_NAMES = ["negative", "neutral", "positive"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(args):
    set_seed(42)
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Rebuild model with same LoRA structure used during training
    model = FinancialTransformer(
        vocab_size=vocab_size,
        d_model=128,
        nhead=2,
        num_layers=2,
        dim_feedforward=512,
        max_len=128,
        dropout=0.1,
        num_classes=NUM_CLASSES,
    )
    for p in model.parameters():
        p.requires_grad = False
    model = inject_lora(model, r=8, alpha=16, dropout=0.05)

    # Load saved LoRA weights
    state = torch.load(args.lora_path, map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    _, _, test_loader = get_clf_loaders(
        args.data_path, tokenizer, max_len=128, batch_size=32, seed=42
    )

    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(y.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds).tolist()
    report = classification_report(
        all_labels, all_preds, target_names=LABEL_NAMES, zero_division=0
    )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n[LoRA Eval] Accuracy: {acc:.4f} | F1 Macro: {f1_macro:.4f}")
    print(report)

    results = {
        "model": "LoRA-adapted (manual injection)",
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 2),
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision_macro": precision,
        "recall_macro": recall,
        "confusion_matrix": cm,
        "classification_report": report,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[LoRA Eval] Results saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", default="results/logs/pretrained_model.pt")
    parser.add_argument("--lora_path", default="results/logs/lora_model.pt")
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument(
        "--tokenizer_path", default="training_code/tokenizer/tokenizer.json"
    )
    parser.add_argument("--output", default="results/metrics/lora_results.json")
    args = parser.parse_args()
    evaluate(args)
