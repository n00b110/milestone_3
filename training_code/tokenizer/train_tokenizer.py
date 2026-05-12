import csv

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

DATA_PATH = "data/data.csv"


def load_texts():
    texts = []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["Sentence"])  # adjust column name if needed
    return texts


tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()

trainer = BpeTrainer(
    vocab_size=8000, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
)

texts = load_texts()
tokenizer.train_from_iterator(texts, trainer)

tokenizer.save("training_code/tokenizer/tokenizer.json")

print("Tokenizer trained.")
