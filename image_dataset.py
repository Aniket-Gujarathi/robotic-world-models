import numpy as np
import torch

from torch.utils.data import Dataset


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