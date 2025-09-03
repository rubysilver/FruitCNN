import torch.nn as nn
from torchvision.models import resnet18, mobilenet_v2, efficientnet_b0
from .scratch import ScratchCNN


def build_model(name: str, num_classes: int):
    name = name.lower()
    if name == "scratch_cnn":
        return ScratchCNN(num_classes)
    if name == "resnet18":
        return resnet18(weights=None, num_classes=num_classes)
    if name == "mobilenet_v2":
        m = mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        return m
    if name == "efficientnet_b0":
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown model: {name}")
