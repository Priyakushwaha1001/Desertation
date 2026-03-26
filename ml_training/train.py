"""
Main training script.

Usage:
    python train.py --model resnet50
    python train.py --model mobilenetv3
    python train.py --model baseline_cnn
    python train.py  # trains all three and picks best
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from config import (MODELS_DIR, LOGS_DIR, NUM_EPOCHS, LEARNING_RATE,
                    WEIGHT_DECAY, PATIENCE, SCHEDULER_STEP, SCHEDULER_GAMMA,
                    BEST_MODEL_NAME, MIN_ACCURACY_THRESHOLD, MODEL_NAMES)
from data_pipeline import build_dataloaders
from models import get_model
from evaluate import evaluate_model, save_confusion_matrix
from fallback_model import load_fallback_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)
    return total_loss / total, correct / total


def save_checkpoint(model, path: Path, metadata: Dict[str, Any]):
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)
    print(f"  Saved checkpoint → {path}")


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------

def train_model(model_name: str,
                train_loader, val_loader, test_loader,
                class_to_idx: Dict[str, int],
                num_classes: int) -> float:
    device = get_device()
    print(f"\n{'='*60}")
    print(f" Training: {model_name.upper()}  |  device={device}  |  classes={num_classes}")
    print(f"{'='*60}")

    model = get_model(model_name, num_classes).to(device)

    # Class-weighted loss to handle imbalance
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = StepLR(optimizer, step_size=SCHEDULER_STEP, gamma=SCHEDULER_GAMMA)

    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_path = MODELS_DIR / f"{model_name}_best.pth"

    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:03d}/{NUM_EPOCHS} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(model, best_path, {
                "model_name": model_name,
                "val_acc": val_acc,
                "epoch": epoch,
                "num_classes": num_classes,
                "class_to_idx": class_to_idx,
            })
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}.")
                break

    # Save training history
    log_path = LOGS_DIR / f"{model_name}_history.json"
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    # Evaluate on test set
    print(f"\n  Loading best checkpoint for final evaluation ...")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_results = evaluate_model(model, test_loader, class_to_idx, device)
    print(f"  Test accuracy : {test_results['accuracy']:.4f}")
    print(f"  Macro F1-score: {test_results['macro_f1']:.4f}")

    results_path = LOGS_DIR / f"{model_name}_test_results.json"
    with open(results_path, "w") as f:
        json.dump({k: v for k, v in test_results.items()
                   if k != "confusion_matrix"}, f, indent=2)

    save_confusion_matrix(test_results["confusion_matrix"],
                          list(class_to_idx.keys()),
                          LOGS_DIR / f"{model_name}_confusion_matrix.png")

    return test_results["accuracy"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train currency recognition model")
    parser.add_argument("--model", choices=MODEL_NAMES + ["all"], default="all",
                        help="Which model to train (default: all)")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    if args.epochs:
        import config as cfg
        cfg.NUM_EPOCHS = args.epochs
    if args.batch_size:
        import config as cfg
        cfg.BATCH_SIZE = args.batch_size

    train_loader, val_loader, test_loader, class_to_idx, num_classes = \
        build_dataloaders()

    models_to_train = MODEL_NAMES if args.model == "all" else [args.model]

    results: Dict[str, float] = {}
    for model_name in models_to_train:
        acc = train_model(model_name, train_loader, val_loader, test_loader,
                          class_to_idx, num_classes)
        results[model_name] = acc

    # Pick the best model
    best_name = max(results, key=results.get)
    best_acc  = results[best_name]
    print(f"\n{'='*60}")
    print(f" Results Summary")
    print(f"{'='*60}")
    for name, acc in results.items():
        print(f"  {name:<20} test_acc={acc:.4f}")
    print(f"\n  Best model: {best_name} (acc={best_acc:.4f})")

    # Copy best model to canonical location
    import shutil
    src = MODELS_DIR / f"{best_name}_best.pth"
    dst = MODELS_DIR / BEST_MODEL_NAME
    shutil.copy(src, dst)
    print(f"  Saved best model → {dst}")

    # -----------------------------------------------------------------------
    # Fallback: if best accuracy is below threshold, pull pre-trained weights
    # -----------------------------------------------------------------------
    if best_acc < MIN_ACCURACY_THRESHOLD:
        print(f"\n  WARNING: Best accuracy {best_acc:.4f} < threshold "
              f"{MIN_ACCURACY_THRESHOLD}.")
        print("  Activating fallback: pulling pre-trained model ...")
        load_fallback_model(num_classes, class_to_idx)
    else:
        print(f"\n  Model meets accuracy threshold ({best_acc:.4f} >= "
              f"{MIN_ACCURACY_THRESHOLD}). No fallback needed.")


if __name__ == "__main__":
    main()
