#!/usr/bin/env bash
# run_all.sh — End-to-end pipeline: pretrain → evaluate base → LoRA fine-tune → evaluate LoRA → plots
# Usage: bash run_all.sh

set -e

TOKENIZER_PATH="training_code/tokenizer/tokenizer.json"
DATA_PATH="data/data.csv"
OUTPUT_DIR="results/logs"
SEED=42

echo " CS5590 M3 — Full Pipeline"
echo "=========================================="

echo ""
echo "[1/5] Pretraining base model..."
python3 code/training/train_pretrain.py \
    --data_path "$DATA_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --epochs 10 \
    --lr 1e-3 \
    --batch_size 32 \
    --seed "$SEED"

echo ""
echo "[2/5] Evaluating base model (linear probe)..."
python3 code/evaluation/evaluate_base.py \
    --model_path "$OUTPUT_DIR/pretrained_model.pt" \
    --data_path "$DATA_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --output "results/metrics/base_results.json"

echo ""
echo "[3/5] Fine-tuning with LoRA..."
python3 code/adaptation/train_lora.py \
    --base_model_path "$OUTPUT_DIR/pretrained_model.pt" \
    --data_path "$DATA_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --epochs 5 \
    --lr 2e-4 \
    --batch_size 32 \
    --seed "$SEED"

echo ""
echo "[4/5] Evaluating LoRA model..."
python3 code/evaluation/evaluate_lora.py \
    --base_model_path "$OUTPUT_DIR/pretrained_model.pt" \
    --lora_path "$OUTPUT_DIR/lora_model.pt" \
    --data_path "$DATA_PATH" \
    --tokenizer_path "$TOKENIZER_PATH" \
    --output "results/metrics/lora_results.json"

echo ""
echo "[5/5] Generating plots and comparison table..."
python3 code/evaluation/generate_plots.py \
    --base_results "results/metrics/base_results.json" \
    --lora_results "results/metrics/lora_results.json" \
    --output_dir "results/plots"

echo ""
echo "=========================================="
echo " Pipeline complete!"
echo " Results: results/metrics/"
echo " Plots:   results/plots/"
echo " Logs:    results/logs/"
echo "=========================================="
