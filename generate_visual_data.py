import numpy as np

from simulator import Simulator
from generate_data import generate_actions

NUM_TRAJECTORIES = 1000
NUM_STEPS = 30
IMAGE_SIZE = 64
DT = 0.1

rng = np.random.default_rng(42)

def generate_visual_dataset():

    simulator = Simulator(dt=DT)

    observations = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS + 1,
         IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    states = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS + 1, 4),
        dtype=np.float32
    )

    actions = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS, 2),
        dtype=np.float32
    )

    i = 0

    while i < NUM_TRAJECTORIES:

        position = rng.uniform(-5, 5, size=2)
        velocity = rng.uniform(-1, 1, size=2)

        initial_state = np.concatenate([
            position, velocity
        ])

        action_sequence = generate_actions(
            NUM_STEPS, DT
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

def visualize_observations(observations):

    import matplotlib.pyplot as plt

    indices = [0, 5, 10, 15, 20, 25, 30]

    fig, axes = plt.subplots(
        1, len(indices),
        figsize=(15, 3)
    )

    for ax, idx in zip(axes, indices):

        ax.imshow(
            observations[idx],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        ax.set_title(f"Step {idx}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    from pathlib import Path

    observations, states, actions = (
        generate_visual_dataset()
    )

    Path("data").mkdir(exist_ok=True)

    np.savez(
        "data/visual_dataset.npz",
        observations=observations,
        states=states,
        actions=actions
    )

    print("Observations:", observations.shape)
    print("States:", states.shape)
    print("Actions:", actions.shape)