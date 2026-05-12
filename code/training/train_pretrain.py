import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_lm_loader
from model import FinancialTransformer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    print(f"[Pretrain] Vocab size: {vocab_size}")

    loader = get_lm_loader(
        args.data_path,
        tokenizer,
        max_len=128,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = FinancialTransformer(
        vocab_size=vocab_size,
        d_model=128,
        nhead=2,
        num_layers=2,
        dim_feedforward=512,
        max_len=128,
        dropout=0.1,
        num_classes=None,
    )
    total, trainable = model.count_parameters()
    print(f"[Pretrain] Total params: {total:,} | Trainable: {trainable:,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    log_lines = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(loader)
        elapsed = time.time() - start
        line = f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Elapsed: {elapsed:.1f}s"
        print(line)
        log_lines.append(line)

    ckpt_path = os.path.join(args.output_dir, "pretrained_model.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"[Pretrain] Model saved to {ckpt_path}")

    with open(os.path.join(args.output_dir, "pretrain_log.txt"), "w") as f:
        f.write("\n".join(log_lines))

    cfg = {
        "vocab_size": vocab_size,
        "d_model": 128,
        "nhead": 2,
        "num_layers": 2,
        "dim_feedforward": 512,
        "max_len": 128,
        "total_params": total,
        "trainable_params": trainable,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    with open(os.path.join(args.output_dir, "pretrain_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/data.csv")
    parser.add_argument(
        "--tokenizer_path", default="training_code/tokenizer/tokenizer.json"
    )
    parser.add_argument("--output_dir", default="results/logs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)
