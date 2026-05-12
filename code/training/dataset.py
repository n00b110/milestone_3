import random

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LMDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len=128):
        df = pd.read_csv(csv_path, header=0)
        text_col = "Sentence"
        self.texts = df[text_col].dropna().tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer.encode(self.texts[idx])
        ids = enc.ids[: self.max_len + 1]
        pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        while len(ids) < self.max_len + 1:
            ids.append(pad_id)
        ids = torch.tensor(ids, dtype=torch.long)
        return ids[:-1], ids[1:]


class SentimentDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_len=128, split="train", seed=42):
        set_seed(seed)
        df = pd.read_csv(csv_path, header=0)
        text_col = "Sentence"
        label_col = "Sentiment"
        df = df[[text_col, label_col]].dropna()
        df.columns = ["text", "label"]
        df["label"] = df["label"].str.lower().str.strip()
        df = df[df["label"].isin(LABEL_MAP)]
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(df)
        train_end = int(0.70 * n)
        val_end = int(0.85 * n)
        if split == "train":
            df = df.iloc[:train_end]
        elif split == "val":
            df = df.iloc[train_end:val_end]
        else:
            df = df.iloc[val_end:]
        self.texts = df["text"].tolist()
        self.labels = [LABEL_MAP[l] for l in df["label"].tolist()]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer.encode(self.texts[idx])
        ids = enc.ids[: self.max_len]
        pad_id = self.tokenizer.token_to_id("[PAD]") or 0
        while len(ids) < self.max_len:
            ids.append(pad_id)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(
            self.labels[idx], dtype=torch.long
        )


def get_lm_loader(
    csv_path, tokenizer, max_len=128, batch_size=32, shuffle=True, seed=42
):
    set_seed(seed)
    ds = LMDataset(csv_path, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def get_clf_loaders(csv_path, tokenizer, max_len=128, batch_size=32, seed=42):
    train_ds = SentimentDataset(csv_path, tokenizer, max_len, "train", seed)
    val_ds = SentimentDataset(csv_path, tokenizer, max_len, "val", seed)
    test_ds = SentimentDataset(csv_path, tokenizer, max_len, "test", seed)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )
