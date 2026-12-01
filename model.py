import numpy as np
import torch
import torch.nn as nn

class DynamicsModel(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, output_dim=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.network(x)
        return x


if __name__ == "__main__":
    model = DynamicsModel()

    x = torch.randn(64, 6)  # Batch of 64 samples, each with 6 features
    predictions = model(x)

    print(model)
    print("Input shape:", x.shape)
    print("Output shape:", predictions.shape)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable parameters:", num_params)
