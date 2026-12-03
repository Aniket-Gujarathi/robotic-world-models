import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(
                in_channels=1, 
                out_channels=16, 
                kernel_size=4, 
                stride=2, 
                padding=1
            ),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU()
        )

        self.projection = nn.Linear(
            64 * 8 * 8,
            latent_dim
        )


    def forward(self, x):
        features = self.features(x)
        features = torch.flatten(
            features, start_dim=1
        )
        z = self.projection(features)

        return z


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
        )

    def forward(self, z):
        features = self.projection(z)

        features = features.reshape(-1, 64, 8, 8)

        reconstruction = self.network(features)

        return reconstruction


class Autoencoder(nn.Module):

    def __init__(self, latent_dim=16):
        super().__init__()

        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):

        z = self.encoder(x)

        reconstruction = self.decoder(z)

        return reconstruction
