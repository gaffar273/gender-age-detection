import os
import sys
import time
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms

from model import build_model

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")
MODEL_SAVE_DIR = os.path.join(OUTPUT_DIR, "saved_models")
DATASET_CACHE = os.path.join(OUTPUT_DIR, "dataset_cache.pt")

AGE_RANGES = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)",
]
GENDER_LABELS = ["Male", "Female"]


class CachedAdienceDataset(Dataset):
    def __init__(self, images, genders, ages, augment=False):
        self.images = images
        self.genders = genders
        self.ages = ages
        self.augment = augment
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].permute(2, 0, 1).float() / 255.0
        img = (img - self.mean) / self.std
        if self.augment and torch.rand(1).item() > 0.5:
            img = img.flip(-1)
        return img, self.genders[idx], self.ages[idx]


def load_cached_dataset():
    if not os.path.exists(DATASET_CACHE):
        print(f"[ERROR] Cache not found. Run preprocess.py first.")
        sys.exit(1)

    print("[INFO] Loading dataset...")
    t0 = time.time()
    cache = torch.load(DATASET_CACHE, weights_only=False)
    X = cache["images"]
    y_gender = cache["genders"]
    y_age = cache["ages"]
    del cache
    print(f"[INFO] Loaded {len(X):,} images in {time.time()-t0:.1f}s")
    return X, y_gender, y_age


def create_dataloaders(X, y_gender, y_age, batch_size=64, val_frac=0.15, test_frac=0.10):
    N = len(X)
    n_test = int(N * test_frac)
    n_val = int(N * val_frac)
    n_train = N - n_val - n_test

    generator = torch.Generator().manual_seed(42)
    train_idx, val_idx, test_idx = random_split(range(N), [n_train, n_val, n_test], generator=generator)

    train_ds = CachedAdienceDataset(X[train_idx.indices], y_gender[train_idx.indices],
                                     y_age[train_idx.indices], augment=True)
    val_ds = CachedAdienceDataset(X[val_idx.indices], y_gender[val_idx.indices],
                                   y_age[val_idx.indices], augment=False)
    test_ds = CachedAdienceDataset(X[test_idx.indices], y_gender[test_idx.indices],
                                    y_age[test_idx.indices], augment=False)

    print(f"[INFO] Split -> Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[GPU] {gpu_name} ({gpu_mem:.1f} GB)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        print("[WARN] No GPU found, training on CPU.")
    return device


def train_one_epoch(model, loader, optimizer, crit_g, crit_a, device, task, scaler):
    model.train()
    total_loss = 0
    g_correct = a_correct = total = 0

    for images, genders, ages in loader:
        images = images.to(device, non_blocking=True)
        genders = genders.to(device, non_blocking=True)
        ages = ages.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = torch.tensor(0.0, device=device)
            if task in ("gender", "both"):
                loss = loss + crit_g(outputs["gender"], genders)
                g_correct += (outputs["gender"].argmax(1) == genders).sum().item()
            if task in ("age", "both"):
                loss = loss + crit_a(outputs["age"], ages)
                a_correct += (outputs["age"].argmax(1) == ages).sum().item()

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        total += images.size(0)

    return total_loss / total, g_correct / total, a_correct / total


@torch.no_grad()
def validate(model, loader, crit_g, crit_a, device, task):
    model.eval()
    total_loss = 0
    g_correct = a_correct = total = 0

    for images, genders, ages in loader:
        images = images.to(device, non_blocking=True)
        genders = genders.to(device, non_blocking=True)
        ages = ages.to(device, non_blocking=True)

        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = torch.tensor(0.0, device=device)
            if task in ("gender", "both"):
                loss = loss + crit_g(outputs["gender"], genders)
                g_correct += (outputs["gender"].argmax(1) == genders).sum().item()
            if task in ("age", "both"):
                loss = loss + crit_a(outputs["age"], ages)
                a_correct += (outputs["age"].argmax(1) == ages).sum().item()

        total_loss += loss.item() * images.size(0)
        total += images.size(0)

    return total_loss / total, g_correct / total, a_correct / total


def plot_history(history, task, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    sns.set_style("darkgrid")

    if task == "both":
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Training History - Gender + Age", fontsize=16, fontweight="bold")

        axes[0, 0].plot(history["train_g"], label="Train"); axes[0, 0].plot(history["val_g"], label="Val")
        axes[0, 0].set_title("Gender Accuracy"); axes[0, 0].legend()

        axes[0, 1].plot(history["train_loss"], label="Train"); axes[0, 1].plot(history["val_loss"], label="Val")
        axes[0, 1].set_title("Loss"); axes[0, 1].legend()

        axes[1, 0].plot(history["train_a"], label="Train"); axes[1, 0].plot(history["val_a"], label="Val")
        axes[1, 0].set_title("Age Accuracy"); axes[1, 0].legend()

        axes[1, 1].plot(history["lr"], color="green")
        axes[1, 1].set_title("Learning Rate"); axes[1, 1].set_yscale("log")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        key = "g" if task == "gender" else "a"
        axes[0].plot(history[f"train_{key}"], label="Train"); axes[0].plot(history[f"val_{key}"], label="Val")
        axes[0].set_title("Accuracy"); axes[0].legend()
        axes[1].plot(history["train_loss"], label="Train"); axes[1].plot(history["val_loss"], label="Val")
        axes[1].set_title("Loss"); axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"training_history_{task}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def train(args):
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    device = get_device()

    X, y_gender, y_age = load_cached_dataset()
    train_loader, val_loader, test_loader = create_dataloaders(X, y_gender, y_age, batch_size=args.batch_size)

    model = build_model(architecture=args.arch, task=args.task, device=str(device))

    # weighted loss to handle class imbalance (rare age groups get higher weight)
    gender_counts = torch.bincount(y_gender, minlength=2).float()
    gender_weights = (1.0 / gender_counts) * gender_counts.sum() / 2.0

    age_counts = torch.bincount(y_age, minlength=8).float()
    age_weights = (1.0 / age_counts) * age_counts.sum() / 8.0

    crit_g = nn.CrossEntropyLoss(weight=gender_weights.to(device), label_smoothing=0.1)
    crit_a = nn.CrossEntropyLoss(weight=age_weights.to(device), label_smoothing=0.1)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda")

    history = {"train_loss": [], "val_loss": [], "train_g": [], "val_g": [],
               "train_a": [], "val_a": [], "lr": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_path = os.path.join(MODEL_SAVE_DIR, f"best_model_{args.arch}_{args.task}.pt")

    print(f"\n{'='*65}")
    print(f"  TRAINING on {device} | {args.arch.upper()} | {args.task} | {args.epochs} epochs")
    print(f"{'='*65}\n")

    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl, tg, ta = train_one_epoch(model, train_loader, optimizer, crit_g, crit_a, device, args.task, scaler)
        vl, vg, va = validate(model, val_loader, crit_g, crit_a, device, args.task)
        scheduler.step(vl)
        lr = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0

        history["train_loss"].append(tl); history["val_loss"].append(vl)
        history["train_g"].append(tg); history["val_g"].append(vg)
        history["train_a"].append(ta); history["val_a"].append(va)
        history["lr"].append(lr)

        line = f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | Loss: {tl:.4f}/{vl:.4f}"
        if args.task in ("gender", "both"): line += f" | Gender: {tg:.1%}/{vg:.1%}"
        if args.task in ("age", "both"):    line += f" | Age: {ta:.1%}/{va:.1%}"
        line += f" | LR: {lr:.1e}"
        print(line)

        if vl < best_val_loss:
            best_val_loss = vl
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "architecture": args.arch,
                         "task": args.task, "epoch": epoch, "val_loss": vl}, best_path)
            print(f"  >> Best model saved (val_loss={vl:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[STOP] Early stopping at epoch {epoch}")
                break

    if args.arch == "mobilenet" and args.fine_tune:
        print(f"\n{'='*65}")
        print("  PHASE 2: Fine-tuning MobileNetV2 backbone")
        print(f"{'='*65}\n")

        ckpt = torch.load(best_path, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.unfreeze_backbone(from_layer=10)
        optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 0.05)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)
        patience_counter = 0
        scaler = torch.amp.GradScaler("cuda")

        for epoch in range(1, args.fine_tune_epochs + 1):
            t0 = time.time()
            tl, tg, ta = train_one_epoch(model, train_loader, optimizer, crit_g, crit_a, device, args.task, scaler)
            vl, vg, va = validate(model, val_loader, crit_g, crit_a, device, args.task)
            scheduler.step(vl)
            lr = optimizer.param_groups[0]["lr"]
            dt = time.time() - t0

            history["train_loss"].append(tl); history["val_loss"].append(vl)
            history["train_g"].append(tg); history["val_g"].append(vg)
            history["train_a"].append(ta); history["val_a"].append(va)
            history["lr"].append(lr)

            line = f"FT {epoch:02d}/{args.fine_tune_epochs} ({dt:.1f}s) | Loss: {tl:.4f}/{vl:.4f}"
            if args.task in ("gender", "both"): line += f" | Gender: {tg:.1%}/{vg:.1%}"
            if args.task in ("age", "both"):    line += f" | Age: {ta:.1%}/{va:.1%}"
            print(line)

            if vl < best_val_loss:
                best_val_loss = vl
                patience_counter = 0
                torch.save({"model_state_dict": model.state_dict(), "architecture": args.arch,
                             "task": args.task, "epoch": epoch, "val_loss": vl}, best_path)
                print(f"  >> Best model saved (val_loss={vl:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= 5:
                    print(f"\n[STOP] Fine-tune early stopping")
                    break

    total_time = time.time() - t_start

    print("\n[INFO] Evaluating on test set...")
    ckpt = torch.load(best_path, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_g, test_a = validate(model, test_loader, crit_g, crit_a, device, args.task)

    final_path = os.path.join(MODEL_SAVE_DIR, f"final_model_{args.arch}_{args.task}.pt")
    torch.save({"model_state_dict": model.state_dict(), "architecture": args.arch, "task": args.task}, final_path)

    plot_history(history, args.task, OUTPUT_DIR)

    report = {
        "architecture": args.arch, "task": args.task,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "training_time_min": round(total_time / 60, 1),
        "test_gender_acc": round(test_g, 4) if args.task in ("gender", "both") else None,
        "test_age_acc": round(test_a, 4) if args.task in ("age", "both") else None,
    }
    with open(os.path.join(OUTPUT_DIR, f"training_report_{args.task}.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'='*65}")
    print(f"  DONE! ({total_time/60:.1f} min on {report['gpu']})")
    print(f"{'='*65}")
    if args.task in ("gender", "both"): print(f"  Test Gender Acc: {test_g:.1%}")
    if args.task in ("age", "both"):    print(f"  Test Age Acc   : {test_a:.1%}")
    print(f"  Model: {final_path}")
    print(f"  Plots: {OUTPUT_DIR}")
    print(f"{'='*65}\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["cnn", "mobilenet"], default="mobilenet")
    p.add_argument("--task", choices=["gender", "age", "both"], default="both")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--fine-tune", action="store_true", default=True)
    p.add_argument("--no-fine-tune", action="store_false", dest="fine_tune")
    p.add_argument("--fine-tune-epochs", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
