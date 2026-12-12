from torch import nn


class CNN1D(nn.Sequential):
    """Apply temporal convolutions to [batch, sensors, time]."""

    def __init__(self, features, widths):
        first, second, third = widths
        super().__init__(
            nn.Conv1d(features, first, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(first, second, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(second, third, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(1),
            nn.Linear(third, 32), nn.ReLU(), nn.Linear(32, 1),
        )
