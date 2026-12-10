import torch
from torch import nn


class BasicBlock(nn.Module):
    def __init__(self, inputs: int, outputs: int, stride: int):
        super().__init__()
        self.path = nn.Sequential(
            nn.Conv1d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm1d(outputs), nn.ReLU(),
            nn.Conv1d(outputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm1d(outputs),
        )
        self.shortcut = nn.Identity() if stride == 1 and inputs == outputs else nn.Sequential(
            nn.Conv1d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm1d(outputs)
        )

    def forward(self, x):
        return torch.relu(self.path(x) + self.shortcut(x))


class ResNet1D18(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.Conv1d(2, 32, 7, 2, 3, bias=False), nn.BatchNorm1d(32),
                  nn.ReLU(), nn.MaxPool1d(3, 2, 1)]
        inputs = 32
        for stage, outputs in enumerate((32, 64, 128, 256)):
            layers.extend([BasicBlock(inputs, outputs, 1 if stage == 0 else 2),
                           BasicBlock(outputs, outputs, 1)])
            inputs = outputs
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(1))
        self.head = nn.Linear(256, 1)

    def extract_features(self, x):
        return self.encoder(x)

    def predict_from_features(self, z):
        return self.head(z)

    def get_regression_weight(self):
        return self.head.weight.flatten()

    def forward(self, x):
        return self.predict_from_features(self.extract_features(x))
