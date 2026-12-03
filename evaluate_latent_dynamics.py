import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from latent_dataset import load_latent_datasets
from latent_dynamics import LatentDynamicsModel

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 128

def main():

    _, _, test_dataset = load_latent_datasets()

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = LatentDynamicsModel().to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/latent_dynamics.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    criterion = nn.MSELoss()

    persistence_loss = 0.0
    extrapolation_loss = 0.0
    model_loss = 0.0

    with torch.no_grad():

        for inputs, targets in test_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            z_prev = inputs[:, :16]
            z_curr = inputs[:, 16:32]

            # Baseline A: Persistence
            persistence = z_curr

            # Baseline B: Linear extrapolation
            extrapolation = 2 * z_curr - z_prev

            # Learned dynamics
            predictions = model(inputs)

            batch_size = inputs.size(0)

            persistence_loss += (
                criterion(persistence, targets).item()
                * batch_size
            )

            extrapolation_loss += (
                criterion(extrapolation, targets).item()
                * batch_size
            )

            model_loss += (
                criterion(predictions, targets).item()
                * batch_size
            )

    n = len(test_dataset)

    print("Persistence MSE:", persistence_loss / n)
    print("Extrapolation MSE:", extrapolation_loss / n)
    print("Learned dynamics MSE:", model_loss / n)


if __name__ == "__main__":
    main()