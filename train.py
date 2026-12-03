import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_datasets, load_image_datasets, load_latent_datasets
from models import DynamicsModel, Autoencoder, LatentDynamicsModel
from utils import DEVICE, POS_WEIGHT

# Each experiment uses the same optimization loop. Autoencoders use the input as target.
def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for batch in loader:
            if isinstance(batch, torch.Tensor):
                inputs = targets = batch.to(DEVICE)
            else:
                inputs, targets = (item.to(DEVICE) for item in batch)
            if training:
                optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * inputs.size(0)
    return total_loss / len(loader.dataset)


def train_one_epoch(model, loader, criterion, optimizer):
    return run_epoch(model, loader, criterion, optimizer)


def validate(model, loader, criterion):
    return run_epoch(model, loader, criterion)


def main():
    parser = argparse.ArgumentParser(description="Train a world model component")
    parser.add_argument("--model", choices=["state_dynamics", "autoencoder", "latent_dynamics"], default="state_dynamics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if any(v is not None and v <= 0 for v in (args.epochs, args.batch_size, args.lr)):
        parser.error("epochs, batch size and learning rate must be positive")
    torch.manual_seed(42)
    print("Using device:", DEVICE)
    if args.model == "state_dynamics":
        loader_fn, model, checkpoint = load_datasets, DynamicsModel(), "best_model.pth"
        default_epochs, default_batch = 100, 64
    elif args.model == "autoencoder":
        loader_fn, model, checkpoint = load_image_datasets, Autoencoder(), "autoencoder_bce.pth"
        default_epochs, default_batch = 30, 64
    else:
        loader_fn, model, checkpoint = load_latent_datasets, LatentDynamicsModel(), "latent_dynamics.pth"
        default_epochs, default_batch = 30, 128
    train, val, _ = loader_fn()
    batch_size = args.batch_size or default_batch
    epochs = args.epochs or default_epochs
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    model = model.to(DEVICE)
    criterion = (nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT], device=DEVICE))
                 if args.model == "autoencoder" else nn.MSELoss())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    Path("checkpoints").mkdir(exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss = validate(model, val_loader, criterion)
        history.append((train_loss, val_loss))
        print(f"Epoch {epoch+1:02d}/{epochs} | Train: {train_loss:.8f} | Val: {val_loss:.8f}")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), Path("checkpoints") / checkpoint)
    if args.plot:
        import matplotlib.pyplot as plt
        plt.plot(range(1, epochs+1), [x[0] for x in history], label="Training")
        plt.plot(range(1, epochs+1), [x[1] for x in history], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid()
        plt.show()

if __name__ == "__main__":
    main()
