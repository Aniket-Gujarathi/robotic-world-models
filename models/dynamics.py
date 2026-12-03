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


class LatentDynamicsModel(nn.Module):

    def __init__(self, latent_dim=16, hidden_dim=128):

        super().__init__()

        self.latent_dim = latent_dim

        input_dim = 2 * latent_dim + 4

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, x):

        z_curr = x[
            :, self.latent_dim:2 * self.latent_dim
        ]

        delta_z = self.network(x)

        return z_curr + delta_z
