import numpy as np
import torch

from torch.utils.data import Dataset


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