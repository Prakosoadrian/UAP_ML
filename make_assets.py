"""Membuat grafik riwayat pelatihan dan confusion matrix dari metrics.json."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

METRICS_PATH = Path("metrics.json")
ASSETS_DIR = Path("assets")
LABELS = ["Rendah", "Sedang", "Tinggi"]
PRIMARY = "#14507A"
ACCENT = "#C0392B"
TEXT = "#17222D"
GRID = "#DCE3E9"


def plot_training_history(history, output_path):
    epochs = [row["epoch"] for row in history]
    losses = [row["loss"] for row in history]
    val_f1s = [row["val_f1"] for row in history]
    best_idx = int(np.argmax(val_f1s))
    best_epoch = epochs[best_idx]
    best_f1 = val_f1s[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("white")

    ax1 = axes[0]
    ax1.plot(epochs, losses, marker="o", color=PRIMARY, linewidth=2.0, markersize=6)
    ax1.set_title("Training Loss per Epoch", fontsize=11.5, fontweight="bold", color=TEXT, pad=10)
    ax1.set_xlabel("Epoch", fontsize=10, color=TEXT)
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, color=TEXT)
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.7, color=GRID)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for ep, val in zip(epochs, losses):
        ax1.annotate(
            f"{val:.4f}",
            (ep, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color=TEXT,
        )
    ax1.set_ylim(min(losses) - 0.015, max(losses) + 0.02)

    ax2 = axes[1]
    ax2.plot(epochs, val_f1s, marker="o", color=PRIMARY, linewidth=2.0, markersize=6, label="val_f1 (makro)")
    ax2.scatter([best_epoch], [best_f1], color=ACCENT, s=85, zorder=5, label=f"Terbaik: epoch {best_epoch} ({best_f1:.4f})")
    ax2.set_title("Validation Macro F1 per Epoch", fontsize=11.5, fontweight="bold", color=TEXT, pad=10)
    ax2.set_xlabel("Epoch", fontsize=10, color=TEXT)
    ax2.set_ylabel("Macro F1", fontsize=10, color=TEXT)
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.7, color=GRID)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for ep, val in zip(epochs, val_f1s):
        offset_y = 9 if ep != 2 else -14
        ax2.annotate(
            f"{val:.4f}",
            (ep, val),
            textcoords="offset points",
            xytext=(0, offset_y),
            ha="center",
            fontsize=8.5,
            color=ACCENT if ep == best_epoch else TEXT,
        )
    ax2.set_ylim(min(val_f1s) - 0.006, max(val_f1s) + 0.007)
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")

    plt.tight_layout(w_pad=2.5)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(matrix, output_path):
    cm = np.array(matrix, dtype=int)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    fig.patch.set_facecolor("white")

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9, colors=TEXT)

    ax.set_title("Confusion Matrix (Data Uji, n = 7.500)", fontsize=12, fontweight="bold", color=TEXT, pad=12)
    ax.set_xlabel("Prediksi", fontsize=10.5, color=TEXT, labelpad=8)
    ax.set_ylabel("Aktual", fontsize=10.5, color=TEXT, labelpad=8)
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_yticks(np.arange(len(LABELS)))
    ax.set_xticklabels(LABELS, fontsize=10, color=TEXT)
    ax.set_yticklabels(LABELS, fontsize=10, color=TEXT)

    threshold = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else TEXT
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)".replace(",", "."),
                ha="center",
                va="center",
                color=color,
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = ASSETS_DIR / "training_history.png"
    confusion_path = ASSETS_DIR / "confusion_matrix.png"
    plot_training_history(metrics["history"], history_path)
    plot_confusion_matrix(metrics["confusion"], confusion_path)
    print(f"Tersimpan: {history_path}")
    print(f"Tersimpan: {confusion_path}")


if __name__ == "__main__":
    main()
