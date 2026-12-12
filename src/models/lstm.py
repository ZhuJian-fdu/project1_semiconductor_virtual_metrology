from torch import nn


class LSTM(nn.Module):
    """Read [batch, time, sensors] and regress from the final hidden state."""

    def __init__(self, features, hidden):
        super().__init__()
        self.recurrent = nn.LSTM(features, hidden, batch_first=True)
        self.regressor = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, inputs):
        _, (hidden, _) = self.recurrent(inputs)
        return self.regressor(hidden[-1])
