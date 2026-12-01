import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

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


if __name__ == "__main__":
    train_dataset, val_dataset, test_dataset = load_datasets()
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")


    for inputs, targets in train_loader:

        print("Input shape:", inputs.shape)
        print("Target shape:", targets.shape)

        print("Example input:", inputs[0])
        print("Example target:", targets[0])

        break