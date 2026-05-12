"""
evaluate_base.py — Evaluate the base pretrained model (with a linear probe)
on the held-out test set for sentiment classification.

The base model is frozen; only a new linear classifier is trained for
5 epochs, then evaluated. This is the fair comparison baseline.

Usage:
    python code/evaluation/evaluate_base.py \
        --model_path results/logs/pretrained_model.pt \
        --data_path data/data.csv \
        --tokenizer_path training_code/tokenizer/tokenizer.json \
        --output results/metrics/base_results.json
"""

import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, classification_report, confusion_matrix
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from dataset import get_clf_loaders
from model import FinancialTransformer

NUM_CLASSES = 3
LABEL_NAMES = ["negative", "neutral", "positive"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_probe(model, train_loader, val_loader, device, epochs=5, lr=1e-3):
    """Train only the classifier head; backbone is frozen."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        # Quick val check
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=-1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        print(f"  Probe epoch {epoch+1} | val_acc={correct/total:.4f}")


def evaluate(args):
    set_seed(42)
    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build classification model, load pretrained backbone
    model = FinancialTransformer(
        vocab_size=vocab_size,
        d_model=128, nhead=2, num_layers=2,
        dim_feedforward=512, max_len=128,
        dropout=0.1, num_classes=NUM_CLASSES,
    )
    pretrained = torch.load(args.model_path, map_location=device)
    state = model.state_dict()
    matched = {k: v for k, v in pretrained.items()
               if k in state and state[k].shape == v.shape}
    state.update(matched)
    model.load_state_dict(state)
    model = model.to(device)

    train_loader, val_loader, test_loader = get_clf_loaders(
        args.data_path, tokenizer, max_len=128, batch_size=32, seed=42
    )

    print("[Base] Training linear probe on frozen backbone...")
    train_probe(model, train_loader, val_loader, device, epochs=5)

    # Evaluate on test set
    model.eval()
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
    report = classification_report(all_labels, all_preds,
                                   target_names=LABEL_NAMES, zero_division=0)

    print("\n[Base] Test Results:")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1 Macro:  {f1_macro:.4f}")
    print(report)

    # Sample predictions for output file
    samples = []
    for i in range(min(20, len(all_preds))):
        samples.append({
            "true": LABEL_NAMES[all_labels[i]],
            "pred": LABEL_NAMES[all_preds[i]],
            "correct": all_labels[i] == all_preds[i],
        })

    results = {
        "model": "base (linear probe)",
        "accuracy": acc,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "precision_macro": precision,
        "recall_macro": recall,
        "confusion_matrix": cm,
        "classification_report": report,
        "sample_predictions": samples,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Base] Results saved to {args.output}")

    # Also write sample predictions text file
    sample_path = "results/sample_outputs/prediction_examples.txt"
    os.makedirs(os.path.dirname(sample_path), exist_ok=True)
    with open(sample_path, "w") as f:
        f.write("=== BASE MODEL SAMPLE PREDICTIONS ===\n\n")
        for i, s in enumerate(samples):
            mark = "✓" if s["correct"] else "✗"
            f.write(f"[{i+1}] True: {s['true']:10s} | Pred: {s['pred']:10s} | {mark}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="results/logs/pretrained_model.pt")
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument("--tokenizer_path", default="training_code/tokenizer/tokenizer.json")
    parser.add_argument("--output", default="results/metrics/base_results.json")
    args = parser.parse_args()
    evaluate(args)
