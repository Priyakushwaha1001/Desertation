"""
Fallback model loader.

If the trained model does not meet the accuracy threshold, this module:
  1. Downloads a MobileNetV3-Large model pre-trained on ImageNet.
  2. Replaces its classifier head to match the project's num_classes.
  3. Saves a ready-to-use checkpoint at MODELS_DIR/best_model.pth so the
     Flask API can load it transparently.

The fallback model will NOT have currency-specific accuracy guarantees but
provides a functional inference endpoint while re-training is performed.
"""
import json
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torchvision.models as tv_models

from config import MODELS_DIR, BEST_MODEL_NAME, DROPOUT_RATE


def load_fallback_model(num_classes: int,
                        class_to_idx: Dict[str, int]) -> nn.Module:
    """
    Download (or reuse cached) MobileNetV3 ImageNet weights, adapt the
    classifier head to num_classes, and save a best_model.pth checkpoint.
    Returns the adapted model.
    """
    print("\n[Fallback] Loading MobileNetV3-Large (ImageNet pretrained) ...")
    model = tv_models.mobilenet_v3_large(
        weights=tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(DROPOUT_RATE),
        nn.Linear(in_features, num_classes),
    )

    # Initialise new head with small random weights
    nn.init.kaiming_normal_(model.classifier[-1][1].weight)
    nn.init.zeros_(model.classifier[-1][1].bias)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "metadata": {
            "model_name":   "mobilenetv3",
            "val_acc":      0.0,           # unknown – fallback
            "epoch":        0,
            "num_classes":  num_classes,
            "class_to_idx": class_to_idx,
            "is_fallback":  True,
        },
    }

    dst = MODELS_DIR / BEST_MODEL_NAME
    torch.save(checkpoint, dst)
    print(f"[Fallback] Saved fallback checkpoint → {dst}")
    print("[Fallback] NOTE: This model uses ImageNet weights only. "
          "Classification accuracy for currency classes will be low until "
          "the model is fine-tuned. Run train.py with more data or epochs.")

    # Also save class mapping alongside
    meta_path = MODELS_DIR / "class_to_idx.json"
    with open(meta_path, "w") as f:
        json.dump(class_to_idx, f, indent=2)
    print(f"[Fallback] Class mapping saved → {meta_path}")

    return model


def load_best_model_for_inference(models_dir: Path = MODELS_DIR):
    """
    Load best_model.pth and return (model, class_to_idx, model_name).
    Raises FileNotFoundError if no checkpoint exists.
    """
    ckpt_path = models_dir / BEST_MODEL_NAME
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No trained model found at {ckpt_path}. "
            "Run train.py first (or fallback_model.py to get a placeholder)."
        )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta = ckpt["metadata"]
    num_classes  = meta["num_classes"]
    model_name   = meta.get("model_name", "mobilenetv3")
    class_to_idx = meta["class_to_idx"]

    from models import get_model
    model = get_model(model_name, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if meta.get("is_fallback"):
        print("WARNING: Running on fallback (ImageNet-only) model. "
              "Predictions may be unreliable.")

    return model, class_to_idx, model_name
