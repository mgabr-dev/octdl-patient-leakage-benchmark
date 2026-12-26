import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(num_classes: int) -> nn.Module:
    """Load ImageNet-pretrained ResNet-18 with full backbone unfrozen for end-to-end fine-tuning."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    for param in model.parameters():
        param.requires_grad = True
    return model
