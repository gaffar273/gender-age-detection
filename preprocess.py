import os
import glob
import re
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
from torchvision import transforms

IMG_SIZE = 227
DATASET_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "dataset_cache.pt")

AGE_RANGES = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)",
]

_RANGE_TUPLES = [(0,2),(4,6),(8,12),(15,20),(25,32),(38,43),(48,53),(60,100)]
_AGE_LABEL_MAP = {}
for idx, (lo, hi) in enumerate(_RANGE_TUPLES):
    for fmt in [f"({lo}, {hi})", f"({lo},{hi})", f"({lo}-{hi})", f"{lo}-{hi}"]:
        _AGE_LABEL_MAP[fmt] = idx


def _map_age(age_str):
    age_str = str(age_str).strip()
    if age_str in _AGE_LABEL_MAP:
        return _AGE_LABEL_MAP[age_str]
    try:
        age_val = int(age_str)
    except ValueError:
        nums = re.findall(r"\d+", age_str)
        if len(nums) >= 2:
            age_val = (int(nums[0]) + int(nums[1])) // 2
        elif len(nums) == 1:
            age_val = int(nums[0])
        else:
            return -1
    for idx, (lo, hi) in enumerate(_RANGE_TUPLES):
        if lo <= age_val <= hi:
            return idx
    if age_val < 0: return 0
    if age_val > 100: return 7
    boundaries = [0, 3, 7, 13, 21, 33, 44, 54, 60]
    for idx in range(len(boundaries) - 1):
        if age_val < boundaries[idx + 1]:
            return idx
    return 7


def _map_gender(g):
    g = str(g).strip().lower()
    if g in ("m", "male"): return 0
    if g in ("f", "female"): return 1
    return -1


def find_faces_dir(dataset_dir):
    for name in ["faces", "aligned"]:
        p = os.path.join(dataset_dir, name)
        if os.path.isdir(p):
            return p
    for subdir in os.listdir(dataset_dir):
        sp = os.path.join(dataset_dir, subdir)
        if os.path.isdir(sp):
            for name in ["faces", "aligned"]:
                p = os.path.join(sp, name)
                if os.path.isdir(p):
                    return p
    return dataset_dir


def preprocess_dataset(dataset_dir):
    os.makedirs(os.path.dirname(DATASET_CACHE), exist_ok=True)

    fold_files = sorted(glob.glob(os.path.join(dataset_dir, "**", "fold_*_data.txt"), recursive=True))
    if not fold_files:
        raise FileNotFoundError(f"No fold files found in {dataset_dir}")
    print(f"[INFO] Found {len(fold_files)} fold files")

    faces_dir = find_faces_dir(dataset_dir)
    print(f"[INFO] Faces dir: {faces_dir}")

    print("[INFO] Scanning image files...")
    existing_files = set()
    for user_dir in tqdm(os.listdir(faces_dir), desc="Scanning"):
        user_path = os.path.join(faces_dir, user_dir)
        if os.path.isdir(user_path):
            for fname in os.listdir(user_path):
                existing_files.add(os.path.join(user_path, fname))
    print(f"[INFO] Found {len(existing_files):,} files on disk")

    all_records = []
    for fold_file in fold_files:
        try:
            df = pd.read_csv(fold_file, sep="\t", on_bad_lines="skip")
        except TypeError:
            df = pd.read_csv(fold_file, sep="\t", error_bad_lines=False)

        for _, row in df.iterrows():
            try:
                user_id = str(row["user_id"]).strip()
                face_id = str(row["face_id"]).strip()
                orig_img = str(row["original_image"]).strip()
                age_idx = _map_age(row["age"])
                gender_idx = _map_gender(row["gender"])
            except (KeyError, TypeError):
                continue

            if age_idx < 0 or gender_idx < 0:
                continue

            img_path = os.path.join(faces_dir, user_id, f"coarse_tilt_aligned_face.{face_id}.{orig_img}")
            if img_path not in existing_files:
                img_path = os.path.join(faces_dir, user_id, f"landmark_aligned_face.{face_id}.{orig_img}")
                if img_path not in existing_files:
                    continue

            all_records.append((img_path, gender_idx, age_idx))

    print(f"[INFO] Matched {len(all_records):,} images with labels")

    images, genders, ages = [], [], []
    failed = 0
    resize = transforms.Resize((IMG_SIZE, IMG_SIZE))

    for img_path, gender_idx, age_idx in tqdm(all_records, desc="Loading images"):
        try:
            img = Image.open(img_path).convert("RGB")
            img = resize(img)
            images.append(np.array(img, dtype=np.uint8))
            genders.append(gender_idx)
            ages.append(age_idx)
        except Exception:
            failed += 1

    print(f"[INFO] Loaded {len(images):,} images ({failed} failed)")

    X = torch.from_numpy(np.stack(images))
    y_gender = torch.tensor(genders, dtype=torch.long)
    y_age = torch.tensor(ages, dtype=torch.long)

    print(f"[INFO] Shape: {X.shape} | Gender: Male={int((y_gender==0).sum())}, Female={int((y_gender==1).sum())}")
    for i, label in enumerate(AGE_RANGES):
        print(f"  {label}: {int((y_age==i).sum())}")

    torch.save({"images": X, "genders": y_gender, "ages": y_age}, DATASET_CACHE)
    size_gb = os.path.getsize(DATASET_CACHE) / (1024**3)
    print(f"[INFO] Saved to {DATASET_CACHE} ({size_gb:.2f} GB)")

    return X, y_gender, y_age


if __name__ == "__main__":
    import kagglehub
    dataset_dir = kagglehub.dataset_download("ttungl/adience-benchmark-gender-and-age-classification")
    preprocess_dataset(dataset_dir)
