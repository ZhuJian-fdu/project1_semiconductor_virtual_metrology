from torch import nn


class MLP(nn.Sequential):
    """Map [batch, features] to a scalar regression output per wafer-stage."""

    def __init__(self, features, widths, dropout):
        layers = []
        for width in widths:
            layers.extend([nn.Linear(features, width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            features = width
        super().__init__(*layers, nn.Linear(features, 1))
