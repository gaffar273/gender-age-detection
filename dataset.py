import os
import re
import glob
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

AGE_RANGES = [
    "(0-2)", "(4-6)", "(8-12)", "(15-20)",
    "(25-32)", "(38-43)", "(48-53)", "(60-100)",
]
GENDER_LABELS = ["Male", "Female"]
IMG_SIZE = 227

_RANGE_TUPLES = [(0,2),(4,6),(8,12),(15,20),(25,32),(38,43),(48,53),(60,100)]
_AGE_LABEL_MAP = {}
for idx, (lo, hi) in enumerate(_RANGE_TUPLES):
    for fmt in [f"({lo}, {hi})", f"({lo},{hi})", f"({lo}-{hi})", f"{lo}-{hi}"]:
        _AGE_LABEL_MAP[fmt] = idx


def _map_age_to_index(age_str):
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


def _map_gender_to_index(gender_str):
    g = str(gender_str).strip().lower()
    if g in ("m", "male"): return 0
    if g in ("f", "female"): return 1
    return -1


def parse_fold_files(dataset_dir):
    fold_files = sorted(glob.glob(os.path.join(dataset_dir, "fold_*_data.txt")))
    if not fold_files:
        fold_files = sorted(glob.glob(os.path.join(dataset_dir, "**", "fold_*_data.txt"), recursive=True))
    if not fold_files:
        raise FileNotFoundError(f"No fold files found in {dataset_dir}")

    print(f"[INFO] Found {len(fold_files)} fold file(s):")
    for f in fold_files:
        print(f"  -> {f}")

    faces_dir = None
    for candidate in ["faces", "aligned"]:
        p = os.path.join(dataset_dir, candidate)
        if os.path.isdir(p):
            faces_dir = p
            break

    if faces_dir is None:
        for subdir in os.listdir(dataset_dir):
            sp = os.path.join(dataset_dir, subdir)
            if os.path.isdir(sp):
                for candidate in ["faces", "aligned"]:
                    p = os.path.join(sp, candidate)
                    if os.path.isdir(p):
                        faces_dir = p
                        break
            if faces_dir:
                break

    if faces_dir is None:
        fold_parent = os.path.dirname(fold_files[0])
        faces_dir = os.path.join(fold_parent, "faces") if os.path.isdir(os.path.join(fold_parent, "faces")) else fold_parent

    print(f"[INFO] Faces directory: {faces_dir}")

    records = []
    for fold_file in fold_files:
        try:
            df = pd.read_csv(fold_file, sep="\t", on_bad_lines="skip")
        except TypeError:
            df = pd.read_csv(fold_file, sep="\t", error_bad_lines=False)

        for _, row in df.iterrows():
            try:
                user_id = str(row["user_id"]).strip()
                face_id = str(row["face_id"]).strip()
                original_image = str(row["original_image"]).strip()
                age_idx = _map_age_to_index(str(row["age"]).strip())
                gender_idx = _map_gender_to_index(str(row["gender"]).strip())
            except (KeyError, TypeError):
                continue

            if age_idx < 0 or gender_idx < 0:
                continue

            img_path = os.path.join(faces_dir, user_id, f"coarse_tilt_aligned_face.{face_id}.{original_image}")
            if not os.path.exists(img_path):
                img_path = os.path.join(faces_dir, user_id, f"landmark_aligned_face.{face_id}.{original_image}")
            if not os.path.exists(img_path):
                possible = glob.glob(os.path.join(faces_dir, user_id, f"*face.{face_id}.{original_image}"))
                if possible:
                    img_path = possible[0]
                else:
                    continue

            records.append({"image_path": img_path, "age_idx": age_idx, "gender_idx": gender_idx})

    result_df = pd.DataFrame(records)
    print(f"[INFO] Total valid samples: {len(result_df)}")
    gender_counts = result_df["gender_idx"].value_counts()
    print(f"[INFO] Gender: Male={gender_counts.get(0, 0)}, Female={gender_counts.get(1, 0)}")
    print("[INFO] Age distribution:")
    for idx, count in result_df["age_idx"].value_counts().sort_index().items():
        print(f"  {AGE_RANGES[idx]}: {count}")
    return result_df


train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class AdienceDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        try:
            img = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))

        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(row["gender_idx"], dtype=torch.long), torch.tensor(row["age_idx"], dtype=torch.long)


def create_dataloaders(df, batch_size=64, val_split=0.15, test_split=0.10, num_workers=4, seed=42):
    train_val_df, test_df = train_test_split(df, test_size=test_split, random_state=seed, stratify=df["age_idx"])
    val_ratio = val_split / (1.0 - test_split)
    train_df, val_df = train_test_split(train_val_df, test_size=val_ratio, random_state=seed, stratify=train_val_df["age_idx"])

    print(f"[INFO] Split -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    train_ds = AdienceDataset(train_df, transform=train_transforms)
    val_ds   = AdienceDataset(val_df,   transform=val_transforms)
    test_ds  = AdienceDataset(test_df,  transform=val_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader
