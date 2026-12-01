import numpy as np

from simulator import Simulator
from generate_data import generate_actions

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

    simulator = Simulator(dt=0.1)

    initial_state = np.array([
        0.0, 0.0, 0.5, 0.5
    ])

    num_steps = 30

    t = np.arange(num_steps) * simulator.dt

    actions = np.column_stack([
        np.cos(t),
        np.sin(t)
    ])

    observations, states = generate_visual_trajectory(
        simulator,
        initial_state,
        actions
    )

    print("Observations:", observations.shape)
    print("States:", states.shape)
    print("Actions:", actions.shape)

    visualize_observations(observations)