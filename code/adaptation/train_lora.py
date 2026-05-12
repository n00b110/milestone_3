"""
train_lora.py — Manual LoRA implementation for FinancialTransformer.
Injects low-rank adapter matrices directly into the classifier linear layer
and the transformer feedforward layers.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from dataset import get_clf_loaders
from model import FinancialTransformer

NUM_CLASSES = 3
LABEL_NAMES = ["negative", "neutral", "positive"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# Manual LoRA layer
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """
    Wraps an existing nn.Linear with LoRA adapters.
    The original weight is frozen; only A and B are trained.
    out = x @ W.T + x @ A.T @ B.T * (alpha / r)
    """

    def __init__(
        self, linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05
    ):
        super().__init__()
        self.linear = linear
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        self.r = r
        self.scale = alpha / r
        in_features = linear.in_features
        out_features = linear.out_features

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.lora_dropout = nn.Dropout(dropout)

        # Expose these so PyTorch's TransformerEncoderLayer fast path can see them
        self.in_features = in_features
        self.out_features = out_features
        self.bias = linear.bias

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        # PyTorch internals access .weight directly — return the frozen base weight
        return self.linear.weight

    def forward(self, x):
        base_out = self.linear(x)
        lora_out = self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base_out + lora_out * self.scale


def inject_lora(model: nn.Module, r: int = 8, alpha: int = 16, dropout: float = 0.05):
    """
    Replace selected Linear layers in the transformer with LoRALinear.
    Targets: feedforward linear1/linear2 in each encoder layer + classifier.
    """
    replaced = []
    for name, module in model.named_children():
        if name == "transformer":
            for layer_idx, layer in enumerate(module.layers):
                # Replace feedforward layers inside each TransformerEncoderLayer
                old1 = layer.linear1
                layer.linear1 = LoRALinear(old1, r, alpha, dropout)
                replaced.append(f"transformer.layers.{layer_idx}.linear1")

                old2 = layer.linear2
                layer.linear2 = LoRALinear(old2, r, alpha, dropout)
                replaced.append(f"transformer.layers.{layer_idx}.linear2")
        elif name == "classifier":
            old = module
            setattr(model, name, LoRALinear(old, r, alpha, dropout))
            replaced.append("classifier")

    print(f"[LoRA] Injected LoRA into: {replaced}")
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def train(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LoRA] Device: {device}")

    # Build classification model and load pretrained backbone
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
    pretrained = torch.load(args.base_model_path, map_location=device)
    state = model.state_dict()
    matched = {
        k: v for k, v in pretrained.items() if k in state and state[k].shape == v.shape
    }
    state.update(matched)
    model.load_state_dict(state)

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze embedding so input representations can adapt
    for p in model.embedding.parameters():
        p.requires_grad = True

    # Inject LoRA (unfreezes lora_A and lora_B inside each LoRALinear)
    model = inject_lora(model, r=args.r, alpha=args.alpha, dropout=args.lora_dropout)
    model = model.to(device)

    total, trainable = count_params(model)
    print(
        f"[LoRA] Total params: {total:,} | Trainable (LoRA): {trainable:,} ({100 * trainable / total:.2f}%)"
    )

    train_loader, val_loader, _ = get_clf_loaders(
        args.data_path,
        tokenizer,
        max_len=128,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()

    log_lines = []
    best_val_acc = 0.0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        correct = total_n = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total_n += y.size(0)

        train_acc = correct / total_n

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=-1)
                val_correct += (preds == y).sum().item()
                val_total += y.size(0)

        val_acc = val_correct / val_total
        elapsed = time.time() - start
        line = (
            f"Epoch {epoch:02d} | Loss: {train_loss / len(train_loader):.4f} | "
            f"TrainAcc: {train_acc:.4f} | ValAcc: {val_acc:.4f} | Elapsed: {elapsed:.1f}s"
        )
        print(line)
        log_lines.append(line)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(args.output_dir, "lora_model.pt")
            torch.save(model.state_dict(), save_path)
            print(f"  → Saved best model (val_acc={val_acc:.4f})")

    with open(os.path.join(args.output_dir, "lora_train_log.txt"), "w") as f:
        f.write("\n".join(log_lines))

    total, trainable = count_params(model)
    cfg = {
        "r": args.r,
        "lora_alpha": args.alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": ["transformer.linear1", "transformer.linear2", "classifier"],
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100 * trainable / total, 2),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "best_val_acc": best_val_acc,
    }
    with open(os.path.join(args.output_dir, "lora_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    print(f"[LoRA] Done. Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", default="results/logs/pretrained_model.pt")
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument(
        "--tokenizer_path", default="training_code/tokenizer/tokenizer.json"
    )
    parser.add_argument("--output_dir", default="results/logs")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
