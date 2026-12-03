import argparse
from pathlib import Path
import numpy as np
import torch
from simulator import Simulator, generate_trajectory
from models import Autoencoder
from utils import DEVICE, LATENT_DIM

DT = 0.1
IMAGE_SIZE = 64
BATCH_SIZE = 128
rng = np.random.default_rng(42)

def generate_initial_state():
    # Randomly generate an initial state [x, y, vx, vy]
    position = rng.uniform(-5, 5, size=2) # Random position in a 2D space
    velocity = rng.uniform(-1, 1, size=2) # Random velocity in a 2D space
    return np.concatenate([position, velocity])

def generate_actions(num_steps, dt):
    pattern = rng.choice([
    "random",
    "constant",
    "sinusoidal",
    "zero"
    ])

    if pattern == "random":
        actions = rng.uniform(-2, 2, size=(num_steps, 2)) # Random actions in a 2D space
    elif pattern == "constant":
        acceleration = rng.uniform(-2, 2, size=2) # Constant acceleration in a 2D space
        actions = np.tile(acceleration, (num_steps, 1)) # Repeat the constant acceleration for all steps
    elif pattern == "sinusoidal":
        t = np.arange(num_steps) * dt

        amplitude = rng.uniform(0.5, 2) # Random amplitude for sinusoidal actions
        frequency = rng.uniform(0.5, 2) # Random frequency for sinusoidal actions
        phase = rng.uniform(0, 2 * np.pi) # Random phase for sinusoidal actions

        actions = amplitude * np.column_stack([np.cos(frequency * t + phase), np.sin(frequency * t + phase)]) # Sinusoidal actions in a 2D space
    else:
        actions = np.zeros((num_steps, 2))

    return actions

def generate_dataset(num_trajectories=1000, num_steps=100):
    simulator = Simulator(dt=DT)
    states = np.zeros(
        (num_trajectories, num_steps, 4),
        dtype=np.float32
    )

    actions = np.zeros(
        (num_trajectories, num_steps, 2),
        dtype=np.float32
    )

    next_states = np.zeros(
        (num_trajectories, num_steps, 4),
        dtype=np.float32
    )

    for i in range(num_trajectories):

        initial_state = generate_initial_state()

        action_sequence = generate_actions(num_steps, DT)

        trajectory = generate_trajectory(
            simulator,
            initial_state,
            action_sequence
        )

        states[i] = trajectory[:-1]
        actions[i] = action_sequence
        next_states[i] = trajectory[1:]

    return states, actions, next_states

def generate_images(num_images=1000):
    image_rng = np.random.default_rng(42)
    simulator = Simulator()

    observations = np.zeros(
        (num_images, IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    positions = image_rng.uniform(
        -8, 8, size=(num_images, 2)
    ).astype(np.float32)

    for i, position in enumerate(positions):
        x, y = position
        simulator.reset([x, y, 0, 0])
        observations[i] = simulator.render()

    return observations, positions

def generate_visual_dataset(num_trajectories=1000, num_steps=30):
    visual_rng = np.random.default_rng(42)

    simulator = Simulator(dt=DT)

    observations = np.zeros(
        (num_trajectories, num_steps + 1,
         IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    states = np.zeros(
        (num_trajectories, num_steps + 1, 4),
        dtype=np.float32
    )

    actions = np.zeros(
        (num_trajectories, num_steps, 2),
        dtype=np.float32
    )

    i = 0

    while i < num_trajectories:

        position = visual_rng.uniform(-5, 5, size=2)
        velocity = visual_rng.uniform(-1, 1, size=2)

        initial_state = np.concatenate([
            position, velocity
        ])

        action_sequence = generate_actions(
            num_steps, DT
        )

        trajectory_images, trajectory_states = (
            generate_visual_trajectory(
                simulator,
                initial_state,
                action_sequence
            )
        )

        # Reject trajectories that leave the visible region
        if np.any(
            np.abs(trajectory_states[:, :2]) > 8.0
        ):
            continue

        observations[i] = trajectory_images
        states[i] = trajectory_states
        actions[i] = action_sequence

        i += 1

    return observations, states, actions

def generate_visual_trajectory(
    simulator,
    initial_state,
    actions
):
    num_steps = len(actions)
    observations = np.zeros(
        (num_steps + 1, 64, 64),
        dtype=np.float32
    )

    states = np.zeros(
        (num_steps + 1, 4),
        dtype=np.float32
    )

    states[0] = simulator.reset(initial_state)
    observations[0] = simulator.render()

    for i, action in enumerate(actions):

        states[i + 1] = simulator.step(action)

        observations[i + 1] = simulator.render()

    return observations, states



def load_autoencoder():
    model = Autoencoder(
                latent_dim=LATENT_DIM
                ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            "checkpoints/autoencoder_bce.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    model.requires_grad_(False) # freeze the autoencoder

    return model

# create latent representations from the frozen autoencoder
def encode_observations(model, observations):
    num_trajectories, num_frames, H, W = (observations.shape)

    images = observations.reshape(-1, H, W)

    latents = []

    with torch.no_grad():
        for i in range(0, len(images), BATCH_SIZE):
            batch = images[i:i + BATCH_SIZE]
            batch = torch.from_numpy(batch).float()
            batch = batch.unsqueeze(1).to(DEVICE)

            z = model.encoder(batch)
            latents.append(z.cpu().numpy())

    latents = np.concatenate(latents, axis=0)
    latents = latents.reshape(
                    num_trajectories,
                    num_frames,
                    LATENT_DIM
                )

    return latents

def main():
    parser = argparse.ArgumentParser(description="Generate world model datasets")
    parser.add_argument("--type", choices=["state", "image", "visual", "latent"], default="state")
    parser.add_argument("--count", type=int, default=1000, help="Number of trajectories or images")
    parser.add_argument("--steps", type=int, help="Steps per trajectory")
    args = parser.parse_args()
    if args.count < 1 or (args.steps is not None and args.steps < 2):
        parser.error("count must be positive and steps must be at least 2")
    Path("data").mkdir(exist_ok=True)
    if args.type == "state":
        states, actions, next_states = generate_dataset(args.count, args.steps or 100)
        path = "data/dataset.npz"
        arrays = dict(states=states, actions=actions, next_states=next_states)
    elif args.type == "image":
        observations, positions = generate_images(args.count)
        path = "data/images.npz"
        arrays = dict(observations=observations, positions=positions)
    elif args.type == "visual":
        observations, states, actions = generate_visual_dataset(args.count, args.steps or 30)
        path = "data/visual_dataset.npz"
        arrays = dict(observations=observations, states=states, actions=actions)
    else:
        with np.load("data/visual_dataset.npz") as data:
            arrays = dict(latents=encode_observations(load_autoencoder(), data["observations"]),
                          states=data["states"], actions=data["actions"])
        path = "data/latent_dataset.npz"
    np.savez(path, **arrays)
    for name, array in arrays.items():
        print(f"{name}: {array.shape}")
    print(f"Saved {path}")

if __name__ == "__main__":
    main()
