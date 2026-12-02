import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from simulator import Simulator

NUM_IMAGES = 1000
IMAGE_SIZE = 64

rng = np.random.default_rng(seed=42)

def generate_images():
    simulator = Simulator()

    observations = np.zeros(
        (NUM_IMAGES, IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    positions = rng.uniform(
        -8, 8, size=(NUM_IMAGES, 2)
    ).astype(np.float32)

    for i, position in enumerate(positions):
        x, y = position
        simulator.reset([x, y, 0, 0])
        observations[i] = simulator.render()

    return observations, positions


if __name__ == "__main__":

    observations, positions = generate_images()

    Path("data").mkdir(exist_ok=True)

    np.savez(
        "data/images.npz",
        observations=observations,
        positions=positions
    )

    print("Observations:", observations.shape)
    print("Positions:", positions.shape)

