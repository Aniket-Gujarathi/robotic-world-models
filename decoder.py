import torch
import torch.nn as nn

class Decoder(nn.Module):
    def __init__(self, latent_dim=16, output_dim=4):
        super().__init__()
        self.projection = nn.Linear(latent_dim, 64 * 8 * 8)

        self.network = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.ReLU(),

            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, z):
        features = self.projection(z)

        features = features.reshape(-1, 64, 8, 8)

        reconstruction = self.network(features)

        return reconstruction