import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from pathlib import Path

from autoencoder import Autoencoder
from image_dataset import load_image_datasets

BATCH_SIZE=64
LEARNING_RATE=1e-3
NUM_EPOCHS=30
LATENT_DIM=16

torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class WeightedMSELoss(nn.Module):

    def __init__(self, alpha=100.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, prediction, target):

        weights = 1.0 + self.alpha * target

        squared_error = (prediction - target)**2

        weighted_error = weights * squared_error

        return weighted_error.mean()

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for images in loader:
        images = images.to(DEVICE)
        optimizer.zero_grad()
        reconstructed = model(images)
        loss = criterion(reconstructed, images)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)


    return total_loss / len(loader.dataset)

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images in loader:

            images = images.to(DEVICE)

            reconstructed = model(images)

            loss = criterion(reconstructed, images)

            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)

def main():

    print("Using device:", DEVICE)

    train_dataset, val_dataset, test_dataset = (
        load_image_datasets()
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

    model = Autoencoder(
        latent_dim=LATENT_DIM
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([100.0], device=DEVICE)
        )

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
                "checkpoints/autoencoder_bce.pth"
            )


if __name__ == "__main__":
    main()



