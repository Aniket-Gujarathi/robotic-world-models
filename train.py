import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import load_datasets
from model import DynamicsModel

from pathlib import Path
import matplotlib.pyplot as plt

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 100

torch.manual_seed(42)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for inputs, targets in loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)

    return total_loss / len(loader.dataset)

def validate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)

    return total_loss / len(loader.dataset)

def plot_losses(train_losses, val_losses):

    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, label="Training")
    plt.plot(epochs, val_losses, label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Dynamics Model Training")
    plt.yscale("log")
    plt.legend()
    plt.grid()

    plt.show()

def main():
    print("Using device:", DEVICE)

    # Load datasets
    train_dataset, val_dataset, test_dataset = load_datasets()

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


    # Initialize model, loss function, and optimizer
    model = DynamicsModel().to(DEVICE)  
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")

    Path("checkpoints").mkdir(exist_ok=True)

    # Training loop
    for epoch in range(NUM_EPOCHS):

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss = validate(
            model, val_loader, criterion
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"Epoch {epoch + 1:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                "checkpoints/best_model.pth"
            )

    plot_losses(train_losses, val_losses)


if __name__ == "__main__":
    main()