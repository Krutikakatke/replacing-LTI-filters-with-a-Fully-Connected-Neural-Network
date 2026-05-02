import torch
import torch.nn as nn

class FIRNet(nn.Module):
    def __init__(self):
        super(FIRNet, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)