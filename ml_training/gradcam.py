"""
Grad-CAM implementation using pytorch-grad-cam library.
Returns a base64-encoded heatmap overlay PNG for the Flask API.
"""
import base64
import io
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import cv2

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False
    print("WARNING: pytorch-grad-cam not installed. "
          "Grad-CAM visualisations will be unavailable.")

from config import MEAN, STD, IMAGE_SIZE


def _get_target_layers(model: nn.Module, model_name: str):
    """Return the final convolutional layer(s) appropriate for each architecture."""
    if model_name == "resnet50":
        return [model.layer4[-1]]
    elif model_name == "mobilenetv3":
        return [model.features[-1]]
    elif model_name == "baseline_cnn":
        # Last Conv2d in the features block
        conv_layers = [m for m in model.features.children()
                       if isinstance(m, nn.Conv2d)]
        return [conv_layers[-1]]
    else:
        raise ValueError(f"Unknown model name for Grad-CAM: {model_name}")


def tensor_to_rgb(tensor: torch.Tensor) -> np.ndarray:
    """Denormalise a (1,3,H,W) tensor back to a (H,W,3) float32 [0,1] array."""
    mean = np.array(MEAN, dtype=np.float32)
    std  = np.array(STD,  dtype=np.float32)
    img = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    return np.clip(img, 0, 1).astype(np.float32)


def generate_gradcam_b64(model: nn.Module,
                          model_name: str,
                          input_tensor: torch.Tensor,
                          target_class: Optional[int] = None,
                          device: torch.device = torch.device("cpu")) -> str:
    """
    Run Grad-CAM and return a base64-encoded PNG string.
    If pytorch-grad-cam is unavailable, returns an empty string.
    """
    if not GRADCAM_AVAILABLE:
        return ""

    model = model.to(device).eval()
    target_layers = _get_target_layers(model, model_name)
    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor.to(device),
                            targets=targets)[0]  # shape (H, W)

    rgb_img = tensor_to_rgb(input_tensor)
    # Resize cam to match image
    grayscale_cam_resized = cv2.resize(grayscale_cam, (IMAGE_SIZE, IMAGE_SIZE))
    visualization = show_cam_on_image(rgb_img, grayscale_cam_resized, use_rgb=True)

    # Encode to base64 PNG
    pil_img = Image.fromarray(visualization)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return b64
