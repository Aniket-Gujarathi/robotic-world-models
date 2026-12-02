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

if __name__ == "__main__":

    from simulator import Simulator

    # Initialize the simulator
    simulator = Simulator(dt=0.1)

    # Place the robot at position (3, 4)
    simulator.reset([3, 4, 1, 0])

    # Generate a visual observation
    observation = simulator.render()

    # Convert NumPy image to PyTorch tensor
    x = torch.from_numpy(observation).float()

    # Add batch and channel dimensions
    x = x.unsqueeze(0).unsqueeze(0)

    # Initialize the encoder
    encoder = Encoder(latent_dim=16)

    # Forward pass
    with torch.no_grad():
        z = encoder(x)

    print("Observation shape:", observation.shape)
    print("Input tensor shape:", x.shape)
    print("Latent shape:", z.shape)
    print("Latent representation:", z)

