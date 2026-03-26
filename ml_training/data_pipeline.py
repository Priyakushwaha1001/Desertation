"""
Data loading, preprocessing, augmentation, and DataLoader construction.
"""
import os
import random
from pathlib import Path
from typing import Tuple, Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import (DATA_DIR, IMAGE_SIZE, MEAN, STD, BATCH_SIZE,
                    TRAIN_RATIO, VAL_RATIO)


# ---------------------------------------------------------------------------
# Albumentations augmentation pipelines
# ---------------------------------------------------------------------------

def get_train_transforms():
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.Perspective(scale=(0.05, 0.1), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.MotionBlur(blur_limit=5, p=0.2),
        A.ColorJitter(hue=0.1, saturation=0.2, p=0.3),
        A.CoarseDropout(max_holes=4, max_height=32, max_width=32, p=0.2),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class BanknoteDataset(Dataset):
    """
    Expects data in ImageFolder format:
        root/class_name/image.jpg
    """

    def __init__(self, samples: List[Tuple[str, int]],
                 class_to_idx: Dict[str, int],
                 transform=None):
        self.samples = samples
        self.class_to_idx = class_to_idx
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = np.array(Image.open(path).convert("RGB"))
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        return image, label


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def discover_samples(root: Path) -> Tuple[List[Tuple[str, int]], Dict[str, int]]:
    """Walk root and collect (image_path, class_idx) pairs."""
    class_dirs = sorted([d for d in root.iterdir()
                         if d.is_dir() and not d.name.startswith(".")])
    class_to_idx = {d.name: i for i, d in enumerate(class_dirs)}
    samples = []
    for d in class_dirs:
        for f in d.rglob("*"):
            if f.suffix.lower() in IMAGE_EXTS:
                samples.append((str(f), class_to_idx[d.name]))
    return samples, class_to_idx


def stratified_split(samples, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=42):
    """Split samples preserving class distribution."""
    from collections import defaultdict
    rng = random.Random(seed)

    by_class: Dict[int, list] = defaultdict(list)
    for s in samples:
        by_class[s[1]].append(s)

    train, val, test = [], [], []
    for cls_samples in by_class.values():
        rng.shuffle(cls_samples)
        n = len(cls_samples)
        t = max(1, int(n * train_ratio))
        v = max(1, int(n * val_ratio))
        train.extend(cls_samples[:t])
        val.extend(cls_samples[t:t + v])
        test.extend(cls_samples[t + v:])

    return train, val, test


def make_weighted_sampler(samples):
    """Inverse-frequency sampler to handle class imbalance."""
    from collections import Counter
    counts = Counter(label for _, label in samples)
    weights = [1.0 / counts[label] for _, label in samples]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def build_dataloaders(data_root: Path = DATA_DIR,
                      batch_size: int = BATCH_SIZE,
                      num_workers: int = 4):
    """
    Walk every sub-directory of data_root (one per Kaggle dataset),
    combine all samples, split, and return DataLoaders + class info.
    """
    all_samples = []
    all_class_to_idx: Dict[str, int] = {}

    for dataset_dir in sorted(data_root.iterdir()):
        if not dataset_dir.is_dir():
            continue
        samps, c2i = discover_samples(dataset_dir)
        # Re-map class indices globally (prefix with dataset name to avoid collision)
        for path, local_idx in samps:
            cls_name = list(c2i.keys())[list(c2i.values()).index(local_idx)]
            global_cls = f"{dataset_dir.name}__{cls_name}"
            if global_cls not in all_class_to_idx:
                all_class_to_idx[global_cls] = len(all_class_to_idx)
            all_samples.append((path, all_class_to_idx[global_cls]))

    if not all_samples:
        raise RuntimeError(f"No images found under {data_root}. "
                           "Run download_datasets.py first.")

    train_s, val_s, test_s = stratified_split(all_samples)

    train_ds = BanknoteDataset(train_s, all_class_to_idx, get_train_transforms())
    val_ds   = BanknoteDataset(val_s,   all_class_to_idx, get_val_transforms())
    test_ds  = BanknoteDataset(test_s,  all_class_to_idx, get_val_transforms())

    train_loader = DataLoader(train_ds,
                              batch_size=batch_size,
                              sampler=make_weighted_sampler(train_s),
                              num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    num_classes = len(all_class_to_idx)
    print(f"Dataset: {len(train_s)} train | {len(val_s)} val | {len(test_s)} test | "
          f"{num_classes} classes")

    return train_loader, val_loader, test_loader, all_class_to_idx, num_classes


def preprocess_single_image(image_path: str) -> torch.Tensor:
    """Preprocess a single image for inference."""
    transform = get_val_transforms()
    image = np.array(Image.open(image_path).convert("RGB"))
    tensor = transform(image=image)["image"]
    return tensor.unsqueeze(0)  # add batch dim


def preprocess_pil_image(pil_image: Image.Image) -> torch.Tensor:
    transform = get_val_transforms()
    image = np.array(pil_image.convert("RGB"))
    tensor = transform(image=image)["image"]
    return tensor.unsqueeze(0)
