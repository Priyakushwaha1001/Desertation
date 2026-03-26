"""
Three model architectures:
  1. BaselineCNN   — trained from scratch
  2. ResNet50      — fine-tuned from ImageNet weights
  3. MobileNetV3   — fine-tuned from ImageNet weights
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
from config import DROPOUT_RATE


# ---------------------------------------------------------------------------
# 1. Baseline CNN (from scratch)
# ---------------------------------------------------------------------------

class BaselineCNN(nn.Module):
    """
    4-block CNN with BatchNorm, MaxPool, and a 2-layer classifier head.
    Sufficient for baseline comparison.
    """

    def __init__(self, num_classes: int, dropout: float = DROPOUT_RATE):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.1),

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.1),

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.2),

            # Block 4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.2),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# 2. Fine-tuned ResNet-50
# ---------------------------------------------------------------------------

def build_resnet50(num_classes: int, dropout: float = DROPOUT_RATE) -> nn.Module:
    model = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)

    # Freeze all backbone layers; only train the final FC + layer4
    for name, param in model.named_parameters():
        if "layer4" not in name and "fc" not in name:
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout / 2),
        nn.Linear(256, num_classes),
    )
    return model


# ---------------------------------------------------------------------------
# 3. Fine-tuned MobileNetV3-Large
# ---------------------------------------------------------------------------

def build_mobilenetv3(num_classes: int, dropout: float = DROPOUT_RATE) -> nn.Module:
    model = tv_models.mobilenet_v3_large(
        weights=tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)

    # Freeze early layers; unfreeze last 3 InvertedResidual blocks + classifier
    features = list(model.features.children())
    for layer in features[:-3]:
        for param in layer.parameters():
            param.requires_grad = False

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_model(name: str, num_classes: int) -> nn.Module:
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    elif name == "resnet50":
        return build_resnet50(num_classes)
    elif name == "mobilenetv3":
        return build_mobilenetv3(num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}. "
                         "Choose from: baseline_cnn, resnet50, mobilenetv3")
