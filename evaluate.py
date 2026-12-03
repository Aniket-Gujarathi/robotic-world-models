import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from simulator import Simulator, generate_trajectory
from models import Autoencoder, DynamicsModel, LatentDynamicsModel
from datasets import load_image_datasets, load_latent_datasets
from utils import DEVICE, load_checkpoint, decode

DT=0.1  
NUM_STEPS=100

def load_model():
    model = DynamicsModel().to(DEVICE)
    model.load_state_dict(
        torch.load(
            "checkpoints/best_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )
    model.eval()
    return model

# autoregressive rollout
def predict_trajectory(model, initial_state, actions):
    num_steps = len(actions)
    trajectory = np.zeros((num_steps + 1, 4))
    trajectory[0] = initial_state
    state = np.array(initial_state, dtype=np.float32)

    with torch.no_grad():

        for i, action in enumerate(actions):

            model_input = np.concatenate([state, action])

            model_input = torch.tensor(
                model_input,
                dtype=torch.float32,
                device=DEVICE
            ).unsqueeze(0)

            prediction = model(model_input)

            state = prediction.squeeze(0).cpu().numpy()

            trajectory[i + 1] = state

    return trajectory

def plot_trajectories(ground_truth, predicted):

    plt.figure(figsize=(8, 6))

    plt.plot(
        ground_truth[:, 0],
        ground_truth[:, 1],
        label="Ground Truth"
    )

    plt.plot(
        predicted[:, 0],
        predicted[:, 1],
        linestyle="--",
        label="Learned Model"
    )

    plt.scatter(
        *ground_truth[0, :2],
        label="Initial Position"
    )

    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.title("Ground Truth vs Learned Dynamics")

    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.show()

def plot_errors(ground_truth, predicted):

    errors = predicted - ground_truth

    position_error = np.linalg.norm(
        errors[:, :2], axis=1
    )

    velocity_error = np.linalg.norm(
        errors[:, 2:], axis=1
    )

    t = np.arange(len(ground_truth)) * DT

    print("Position RMSE:",
          np.sqrt(np.mean(position_error**2)), "m")

    print("Velocity RMSE:",
          np.sqrt(np.mean(velocity_error**2)), "m/s")

    print("Final position error:",
          position_error[-1], "m")

    print("Final velocity error:",
          velocity_error[-1], "m/s")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    axes[0].plot(t, position_error)
    axes[0].set_ylabel("Position Error [m]")
    axes[0].grid()

    axes[1].plot(t, velocity_error)
    axes[1].set_ylabel("Velocity Error [m/s]")
    axes[1].set_xlabel("Time [s]")
    axes[1].grid()

    fig.suptitle("Autoregressive Rollout Error")

    plt.tight_layout()
    plt.show()

def evaluate_state_dynamics():

    model = load_model()

    simulator = Simulator(dt=DT)

    initial_state = np.array([
        0.0, 0.0, 0.5, 0.5
    ])

    t = np.arange(NUM_STEPS) * DT

    actions = np.column_stack([
        np.cos(t),
        np.sin(t)
    ])

    ground_truth = generate_trajectory(
        simulator,
        initial_state,
        actions
    )

    predicted = predict_trajectory(
        model,
        initial_state,
        actions
    )

    print("Ground truth:", ground_truth.shape)
    print("Prediction:", predicted.shape)

    print("Final ground truth:", ground_truth[-1])
    print("Final prediction:", predicted[-1])

    plot_trajectories(ground_truth, predicted)
    plot_errors(ground_truth, predicted)

def evaluate_autoencoder(corrected=False):

    _, _, test_dataset = load_image_datasets()

    model = Autoencoder(latent_dim=16).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/autoencoder_bce.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    images = torch.stack([
        test_dataset[i] for i in range(min(8, len(test_dataset)))
    ]).to(DEVICE)

    with torch.no_grad():
        latent = model.encoder(images)
        reconstructed = decode(model, latent, corrected=corrected)
        print("Input max:", images.max().item())

        print("Prediction min:", reconstructed.min().item())
        print("Prediction max:", reconstructed.max().item())
        print("Prediction mean:", reconstructed.mean().item())

        print("Latent min:", latent.min().item())
        print("Latent max:", latent.max().item())
        print("Latent std:", latent.std().item())

    print("Images:", images.shape)
    print("Latent:", latent.shape)
    print("Reconstructed:", reconstructed.shape)

    images = images.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()

    fig, axes = plt.subplots(
        2, len(images), figsize=(16, 4), squeeze=False
    )

    for i in range(len(images)):

        axes[0, i].imshow(
            images[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1, i].imshow(
            reconstructed[i, 0],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    axes[0, 0].set_title("Original")
    axes[1, 0].set_title("Reconstructed")

    plt.tight_layout()
    plt.show()

BATCH_SIZE = 128

def evaluate_latent_dynamics():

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

@torch.no_grad()
def rollout(model, initial_latents, actions):
    z_prev, z_curr = initial_latents[0:1], initial_latents[1:2]
    predictions = [z_prev, z_curr]
    for t in range(1, len(actions)):
        x = torch.cat([z_prev, z_curr, actions[t-1:t], actions[t:t+1]], dim=-1)
        z_next = model(x)
        predictions.append(z_next)
        z_prev, z_curr = z_curr, z_next
    return torch.cat(predictions, dim=0)


@torch.no_grad()
def evaluate_rollout(test_index=0, corrected=False):
    with np.load("data/latent_dataset.npz") as data:
        latents, actions = data["latents"], data["actions"]
    indices = np.random.default_rng(42).permutation(len(latents))
    test_indices = indices[int(0.9 * len(indices)):]
    idx = test_indices[test_index]
    truth = torch.from_numpy(latents[idx]).float().to(DEVICE)
    actions = torch.from_numpy(actions[idx]).float().to(DEVICE)
    ae = load_checkpoint(Autoencoder(), "checkpoints/autoencoder_bce.pth")
    model = load_checkpoint(LatentDynamicsModel(), "checkpoints/latent_dynamics.pth")
    predictions = rollout(model, truth[:2], actions)
    errors = (predictions - truth).square().mean(dim=-1)
    print("Trajectory index:", idx)
    print("Rollout latent MSE (predicted frames only):", errors[2:].mean().item())
    print("Final latent MSE:", errors[-1].item())
    target_images = decode(ae, truth, corrected).cpu().numpy()
    predicted_images = decode(ae, predictions, corrected).cpu().numpy()
    steps = np.unique(np.linspace(0, len(truth)-1, min(8, len(truth)), dtype=int))
    fig, axes = plt.subplots(2, len(steps), figsize=(16, 5), squeeze=False)
    for col, t in enumerate(steps):
        for row, images in enumerate([target_images, predicted_images]):
            axes[row, col].imshow(images[t, 0], cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[0, col].set_title(f"t={t}")
    axes[0, 0].set_ylabel("Target reconstruction")
    axes[1, 0].set_ylabel("Predicted")
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate a world model component")
    parser.add_argument("--model", choices=["state_dynamics", "autoencoder", "latent_dynamics"], default="state_dynamics")
    parser.add_argument("--rollout", action="store_true", help="Autoregressive latent rollout")
    parser.add_argument("--test-index", type=int, default=0)
    parser.add_argument("--corrected", action="store_true", help="Undo theoretical weighted BCE intensity bias")
    args = parser.parse_args()
    if args.rollout and args.model != "latent_dynamics":
        parser.error("--rollout requires --model latent_dynamics")
    if args.model == "state_dynamics":
        evaluate_state_dynamics()
    elif args.model == "autoencoder":
        evaluate_autoencoder(args.corrected)
    elif args.rollout:
        evaluate_rollout(args.test_index, args.corrected)
    else:
        evaluate_latent_dynamics()

if __name__ == "__main__":
    main()
