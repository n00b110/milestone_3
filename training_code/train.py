import torch
import torch.nn as nn
from dataset import TextDataset
from model import TinyModel
from tokenizers import Tokenizer

# ---- settings ----
SEQ_LEN = 128
STEPS = 50
LR = 1e-3

# ---- load tokenizer ----
tokenizer = Tokenizer.from_file("training_code/tokenizer/tokenizer.json")
vocab_size = tokenizer.get_vocab_size()

# ---- load data (FIXED FOR YOUR DATASET) ----
texts = []
with open("data/data.csv", encoding="utf-8") as f:
    lines = f.readlines()

    for line in lines[1:]:  # skip header
        parts = line.strip().rsplit(" ", 1)

        if len(parts) == 2:
            sentence, label = parts
            texts.append(sentence)

# ---- dataset ----
dataset = TextDataset(texts, tokenizer, SEQ_LEN)

# ---- model ----
device = "cuda" if torch.cuda.is_available() else "cpu"
model = TinyModel(vocab_size).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()

print("Starting training...\n")

# ---- training loop ----
for step in range(STEPS):
    x, y = dataset[step % len(dataset)]

    x = x.unsqueeze(0).to(device)
    y = y.unsqueeze(0).to(device)

    logits = model(x)

    loss = loss_fn(logits.view(-1, vocab_size), y.view(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print(f"Step {step} | Loss: {loss.item():.4f}")

print("\nDone.")
