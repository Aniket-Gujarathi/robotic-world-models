import torch.nn as nn
import torch

from encoder import Encoder
from decoder import Decoder


class Autoencoder(nn.Module):

    def __init__(self, latent_dim=16):
        super().__init__()

        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def forward(self, x):

        z = self.encoder(x)

        reconstruction = self.decoder(z)

        return reconstruction

if __name__ == "__main__":

    from simulator import Simulator
    import matplotlib.pyplot as plt

    simulator = Simulator()

    simulator.reset([3, 4, 1, 0])

    observation = simulator.render()

    x = torch.from_numpy(observation).float()

    x = x.unsqueeze(0).unsqueeze(0)

    model = Autoencoder(latent_dim=16)

    with torch.no_grad():

        z = model.encoder(x)

        reconstruction = model.decoder(z)

    print("Input:", x.shape)
    print("Latent:", z.shape)
    print("Reconstruction:", reconstruction.shape)

    fig, axes = plt.subplots(1, 2)

    axes[0].imshow(
        observation,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0].set_title("Original")

    axes[1].imshow(
        reconstruction[0, 0].cpu().numpy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Reconstruction")

    plt.show()