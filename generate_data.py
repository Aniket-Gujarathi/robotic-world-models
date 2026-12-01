import numpy as np

from simulator import Simulator, generate_trajectory

NUM_TRAJECTORIES = 1000
NUM_STEPS = 100
DT = 0.1

rng = np.random.default_rng(seed=42)

# each trajectory will start from a random initial state and follow a sequence of random actions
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

def generate_dataset():
    simulator = Simulator(dt=DT)
    states = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS, 4),
        dtype=np.float32
    )

    actions = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS, 2),
        dtype=np.float32
    )

    next_states = np.zeros(
        (NUM_TRAJECTORIES, NUM_STEPS, 4),
        dtype=np.float32
    )

    for i in range(NUM_TRAJECTORIES):

        initial_state = generate_initial_state()

        action_sequence = generate_actions(NUM_STEPS, DT)

        trajectory = generate_trajectory(
            simulator,
            initial_state,
            action_sequence
        )

        states[i] = trajectory[:-1]
        actions[i] = action_sequence
        next_states[i] = trajectory[1:]

    return states, actions, next_states


if __name__ == "__main__":

    states, actions, next_states = generate_dataset()

    np.savez(
        "data/dataset.npz",
        states=states,
        actions=actions,
        next_states=next_states
    )

    print("States:", states.shape)
    print("Actions:", actions.shape)
    print("Next states:", next_states.shape)