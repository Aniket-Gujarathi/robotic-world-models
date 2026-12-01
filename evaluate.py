import numpy as np
import torch

import matplotlib.pyplot as plt

from simulator import Simulator, generate_trajectory
from model import DynamicsModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

def main():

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


if __name__ == "__main__":
    main()