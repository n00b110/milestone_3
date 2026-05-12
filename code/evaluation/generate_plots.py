"""
generate_plots.py — Generate comparison bar chart and confusion matrix plots.

Usage:
    python code/evaluation/generate_plots.py \
        --base_results results/metrics/base_results.json \
        --lora_results results/metrics/lora_results.json \
        --output_dir results/plots
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABEL_NAMES = ["negative", "neutral", "positive"]


def load(path):
    with open(path) as f:
        return json.load(f)


def plot_comparison_bar(base, lora, out_dir):
    metrics = ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]
    labels = ["Accuracy", "F1 Macro", "F1 Weighted", "Precision", "Recall"]
    base_vals = [base[m] for m in metrics]
    lora_vals = [lora[m] for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, base_vals, width, label="Base (Linear Probe)", color="#4c72b0")
    bars2 = ax.bar(x + width / 2, lora_vals, width, label="LoRA Adapted", color="#dd8452")

    ax.set_xlabel("Metric", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Base vs. LoRA-Adapted Model: Classification Metrics", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "comparison_bar.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plots] Saved {path}")


def plot_confusion_matrix(results, title, filename, out_dir):
    cm = np.array(results["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set(xticks=range(len(LABEL_NAMES)), yticks=range(len(LABEL_NAMES)),
           xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
           ylabel="True label", xlabel="Predicted label", title=title)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    path = os.path.join(out_dir, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plots] Saved {path}")


def print_results_table(base, lora):
    print("\n" + "="*60)
    print(f"{'Metric':<20} {'Base':>10} {'LoRA':>10} {'Delta':>10}")
    print("-"*60)
    metrics = [
        ("Accuracy", "accuracy"),
        ("F1 Macro", "f1_macro"),
        ("F1 Weighted", "f1_weighted"),
        ("Precision (macro)", "precision_macro"),
        ("Recall (macro)", "recall_macro"),
    ]
    for label, key in metrics:
        b, l = base[key], lora[key]
        delta = l - b
        sign = "+" if delta >= 0 else ""
        print(f"{label:<20} {b:>10.4f} {l:>10.4f} {sign}{delta:>9.4f}")
    print("="*60)
    total = lora.get("total_params", "N/A")
    trainable = lora.get("trainable_params", "N/A")
    pct = lora.get("trainable_pct", "N/A")
    print(f"\nLoRA adapter: r=8, alpha=16, dropout=0.05")
    print(f"Total params: {total:,} | Trainable (LoRA): {trainable:,} ({pct}%)")


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    base = load(args.base_results)
    lora = load(args.lora_results)

    print_results_table(base, lora)
    plot_comparison_bar(base, lora, args.output_dir)
    plot_confusion_matrix(base, "Base Model Confusion Matrix", "base_confusion.png", args.output_dir)
    plot_confusion_matrix(lora, "LoRA Model Confusion Matrix", "lora_confusion.png", args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_results", default="results/metrics/base_results.json")
    parser.add_argument("--lora_results", default="results/metrics/lora_results.json")
    parser.add_argument("--output_dir", default="results/plots")
    args = parser.parse_args()
    main(args)
