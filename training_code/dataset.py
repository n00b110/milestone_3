import torch


class TextDataset:
    def __init__(self, texts, tokenizer, seq_len=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.seq_len = seq_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        tokens = self.tokenizer.encode(self.texts[idx]).ids

        tokens = tokens[: self.seq_len]
        tokens += [0] * (self.seq_len - len(tokens))

        x = torch.tensor(tokens[:-1])
        y = torch.tensor(tokens[1:])

        return x, y
