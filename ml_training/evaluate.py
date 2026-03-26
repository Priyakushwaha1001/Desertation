"""
Evaluation utilities: accuracy, macro F1, per-class metrics, confusion matrix.
"""
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_score, recall_score,
                             confusion_matrix, classification_report)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(model: nn.Module,
                   loader,
                   class_to_idx: Dict[str, int],
                   device: torch.device) -> Dict[str, Any]:
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in tqdm(loader, desc="  Evaluating", leave=False):
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = probs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    classes = [k for k, v in sorted(class_to_idx.items(), key=lambda x: x[1])]

    return {
        "accuracy":         accuracy_score(all_labels, all_preds),
        "macro_f1":         f1_score(all_labels, all_preds, average="macro",
                                     zero_division=0),
        "macro_precision":  precision_score(all_labels, all_preds, average="macro",
                                            zero_division=0),
        "macro_recall":     recall_score(all_labels, all_preds, average="macro",
                                         zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds),
        "report":           classification_report(all_labels, all_preds,
                                                   target_names=classes,
                                                   zero_division=0),
        "classes":          classes,
    }


def save_confusion_matrix(cm: np.ndarray,
                          class_names: List[str],
                          output_path: Path,
                          max_classes: int = 40):
    """Save a confusion matrix heatmap. Truncates to max_classes for readability."""
    if len(class_names) > max_classes:
        cm = cm[:max_classes, :max_classes]
        class_names = class_names[:max_classes]

    fig_size = max(10, len(class_names) // 2)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(cm, annot=len(class_names) <= 20,
                fmt="d", cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved → {output_path}")
