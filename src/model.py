import torch
import torch.nn as nn
from torchvision import models

import math
import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def split_backbone(arch, pretrained):
    model = models.get_model(
        arch,
        weights="DEFAULT" if pretrained else None
    )

    trunk = nn.Sequential(
        model.conv1,
        model.bn1,
        model.relu,
        model.maxpool,
        model.layer1,
        model.layer2,
        model.layer3
    )

    tail = model.layer4

    width = model.fc.in_features

    return trunk, tail, width
