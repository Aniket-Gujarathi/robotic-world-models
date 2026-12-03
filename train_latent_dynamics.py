import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from latent_dataset import load_latent_datasets
from latent_dynamics import LatentDynamicsModel
from train import train_one_epoch, validate

BATCH_SIZE = 128
LEARNING_RATE = 1e-3
NUM_EPOCHS = 30

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)

def main():

    print("Using device:", DEVICE)

    train_dataset, val_dataset, test_dataset = (
        load_latent_datasets()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = LatentDynamicsModel().to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(NUM_EPOCHS):

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss = validate(
            model, val_loader, criterion
        )

        print(
            f"Epoch {epoch + 1:02d}/{NUM_EPOCHS} | "
            f"Train: {train_loss:.8f} | "
            f"Val: {val_loss:.8f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/latent_dynamics.pth"
            )


if __name__ == "__main__":
    main()