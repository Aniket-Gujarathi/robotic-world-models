import numpy as np
import torch
from torch.utils.data import Dataset

class DynamicsDataset(Dataset):
    def __init__(self, states, actions, next_states):
        states = states.reshape(-1, 4)
        actions = actions.reshape(-1, 2)
        next_states = next_states.reshape(-1, 4)

        inputs = np.concatenate([states, actions], axis=1)

        self.X = torch.from_numpy(inputs).float()
        self.Y = torch.from_numpy(next_states).float()

    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def load_datasets(path="data/dataset.npz"):
    data = np.load(path)

    states = data["states"]
    actions = data["actions"]
    next_states = data["next_states"]

    num_trajectories = len(states)

    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(num_trajectories)

    train_end = int(0.8 * num_trajectories)
    val_end = int(0.9 * num_trajectories)

    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    train_dataset = DynamicsDataset(states[train_indices], actions[train_indices], next_states[train_indices])
    val_dataset = DynamicsDataset(states[val_indices], actions[val_indices], next_states[val_indices])
    test_dataset = DynamicsDataset(states[test_indices], actions[test_indices], next_states[test_indices])

    return train_dataset, val_dataset, test_dataset


class ImageDataset(Dataset):
    def __init__(self, observations):
        self.observations = torch.from_numpy(
            observations
        ).float()

        self.observations = self.observations.unsqueeze(1)

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, idx):
        return self.observations[idx]

def load_image_datasets(path="data/images.npz"):

    data = np.load(path)

    observations = data["observations"]

    rng = np.random.default_rng(42)

    indices = rng.permutation(len(observations))

    train_end = int(0.8 * len(indices))
    val_end = int(0.9 * len(indices))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    train_dataset = ImageDataset(
        observations[train_idx]
    )

    val_dataset = ImageDataset(
        observations[val_idx]
    )

    test_dataset = ImageDataset(
        observations[test_idx]
    )

    return train_dataset, val_dataset, test_dataset


class LatentDynamicsDataset(Dataset):

    def __init__(self, latents, actions):

        z_prev = latents[:, :-2, :]
        z_curr = latents[:, 1:-1, :]
        z_next = latents[:, 2:, :]

        a_prev = actions[:, :-1, :]
        a_curr = actions[:, 1:, :]

        inputs = np.concatenate(
            [z_prev, z_curr, a_prev, a_curr],
            axis=-1
        )

        self.X = torch.from_numpy(
            inputs.reshape(-1, 36)
        ).float()

        self.Y = torch.from_numpy(
            z_next.reshape(-1, 16)
        ).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def load_latent_datasets(
    path="data/latent_dataset.npz"
):

    data = np.load(path)

    latents = data["latents"]
    actions = data["actions"]

    rng = np.random.default_rng(42)

    indices = rng.permutation(len(latents))

    train_end = int(0.8 * len(indices))
    val_end = int(0.9 * len(indices))

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    train_dataset = LatentDynamicsDataset(
        latents[train_idx],
        actions[train_idx]
    )

    val_dataset = LatentDynamicsDataset(
        latents[val_idx],
        actions[val_idx]
    )

    test_dataset = LatentDynamicsDataset(
        latents[test_idx],
        actions[test_idx]
    )

    return train_dataset, val_dataset, test_dataset
