import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix

from dataset import parse_fold_files, create_dataloaders, AGE_RANGES, GENDER_LABELS
from model import build_model

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")


def plot_confusion_matrix(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype("float") / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(max(8, len(labels)), max(6, len(labels) - 1)))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j + 0.5, i + 0.75, f"(n={cm[i, j]})",
                    ha="center", va="center", fontsize=7, color="gray")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Confusion matrix saved to: {save_path}")


def plot_per_class_accuracy(y_true, y_pred, labels, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(max(8, len(labels)), 5))
    colors = sns.color_palette("viridis", len(labels))
    bars = ax.bar(labels, per_class_acc * 100, color=colors, edgecolor="black", linewidth=0.5)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{acc:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.axhline(y=np.mean(per_class_acc) * 100, color="red", linestyle="--",
               label=f"Mean: {np.mean(per_class_acc):.1%}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Per-class accuracy saved to: {save_path}")


@torch.no_grad()
def evaluate(args):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Loading model: {args.model}")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    arch = checkpoint.get("architecture", args.arch)
    task = checkpoint.get("task", args.task)

    model = build_model(architecture=arch, task=task, device=str(device))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if not args.dataset_dir:
        import kagglehub
        dataset_dir = kagglehub.dataset_download("ttungl/adience-benchmark-gender-and-age-classification")
    else:
        dataset_dir = args.dataset_dir

    df = parse_fold_files(dataset_dir)
    _, _, test_loader = create_dataloaders(df, batch_size=64, num_workers=args.workers)

    all_gender_true, all_gender_pred = [], []
    all_age_true, all_age_pred = [], []

    for images, genders, ages in test_loader:
        images = images.to(device)
        outputs = model(images)

        if task in ("gender", "both"):
            all_gender_true.extend(genders.numpy())
            all_gender_pred.extend(outputs["gender"].cpu().argmax(1).numpy())
        if task in ("age", "both"):
            all_age_true.extend(ages.numpy())
            all_age_pred.extend(outputs["age"].cpu().argmax(1).numpy())

    if task in ("gender", "both"):
        print(f"\n{'='*60}\n  GENDER CLASSIFICATION REPORT\n{'='*60}")
        print(classification_report(all_gender_true, all_gender_pred, target_names=GENDER_LABELS))
        plot_confusion_matrix(all_gender_true, all_gender_pred, GENDER_LABELS,
                              "Gender - Confusion Matrix", os.path.join(OUTPUT_DIR, "confusion_matrix_gender.png"))
        plot_per_class_accuracy(all_gender_true, all_gender_pred, GENDER_LABELS,
                                "Gender - Per-Class Accuracy", os.path.join(OUTPUT_DIR, "per_class_accuracy_gender.png"))

    if task in ("age", "both"):
        print(f"\n{'='*60}\n  AGE CLASSIFICATION REPORT\n{'='*60}")
        print(classification_report(all_age_true, all_age_pred, target_names=AGE_RANGES))
        plot_confusion_matrix(all_age_true, all_age_pred, AGE_RANGES,
                              "Age - Confusion Matrix", os.path.join(OUTPUT_DIR, "confusion_matrix_age.png"))
        plot_per_class_accuracy(all_age_true, all_age_pred, AGE_RANGES,
                                "Age - Per-Class Accuracy", os.path.join(OUTPUT_DIR, "per_class_accuracy_age.png"))

    print(f"\n[INFO] All evaluation outputs saved to: {OUTPUT_DIR}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", "-m", required=True)
    p.add_argument("--task", choices=["gender", "age", "both"], default="both")
    p.add_argument("--arch", choices=["cnn", "mobilenet"], default="mobilenet")
    p.add_argument("--dataset-dir", type=str, default=None)
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
