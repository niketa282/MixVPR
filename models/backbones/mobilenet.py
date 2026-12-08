import torch.nn as nn
import torchvision


class MobileNetV2(nn.Module):
    def __init__(self, pretrained=True, layers_to_freeze=2):
        super().__init__()

        weights = 'IMAGENET1K_V1' if pretrained else None
        m = torchvision.models.mobilenet_v2(weights=weights)

        # TODO 1: keep only blocks 0..13 of m.features
        # hint: a slice of m.features, like a list
        self.features = m.features[:14]

        # TODO 2: freeze the first few blocks so they don't change during training
        # hint: loop over the first `layers_to_freeze` blocks of self.features
        #       and call .requires_grad_(False) on each (resnet.py does the same thing)
        if pretrained:
            for i, block in enumerate(self.features):
                if i < layers_to_freeze:
                    block.requires_grad_(False)
           

        # TODO 3: how many channels come out of block 13?
        self.out_channels = 96

    def forward(self, x):
        return self.features(x)
