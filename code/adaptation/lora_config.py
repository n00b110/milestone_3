"""
lora_config.py — LoRA adaptation configuration.

Defines the PEFT LoRA config applied to the FinancialTransformer's
linear layers inside the TransformerEncoderLayer.

Key settings:
  r=8          : rank of the low-rank decomposition
  lora_alpha=16: scaling factor (effective lr scale = alpha/r = 2)
  lora_dropout=0.05
  target_modules: the specific nn.Linear layers to adapt

Note: Since FinancialTransformer is a custom PyTorch model (not a
HuggingFace PreTrainedModel), we wrap it in a thin HF-compatible
wrapper and apply LoraConfig via get_peft_model().
"""

from peft import LoraConfig, TaskType

LORA_CONFIG = LoraConfig(
    task_type=TaskType.SEQ_CLS,        # sequence classification
    r=8,                                # low-rank dimension
    lora_alpha=16,                      # scaling: alpha/r = 2.0
    lora_dropout=0.05,
    bias="none",
    # Target the query/value projections in each attention layer,
    # plus the classifier head linear layer.
    target_modules=["self_attn.in_proj_weight"],  # overridden in train_lora.py
    inference_mode=False,
)

# Training hyperparameters for LoRA fine-tuning
LORA_TRAIN_CONFIG = {
    "lr": 2e-4,
    "weight_decay": 0.01,
    "epochs": 5,
    "batch_size": 32,
    "warmup_steps": 50,
    "seed": 42,
    "max_len": 128,
}
