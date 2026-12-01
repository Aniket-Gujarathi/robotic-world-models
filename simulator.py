import numpy as np

class Simulator:
    def __init__(self,dt: float = 0.1):
        self.dt = dt
        # Initialize the state vector [x, y, vx, vy]
        self.state = np.zeros(4)

        # Define the state transition matrix A and control input matrix B
        self.A = np.array([[1, 0, self.dt, 0],
                           [0, 1, 0, self.dt],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]])

        self.B = np.array([[0.5*dt**2, 0],
                           [0, 0.5*dt**2],
                           [self.dt, 0],
                           [0, self.dt]])

        

    # Reset the simulator to the initial state
    def reset(self, initial_state=None):
        if initial_state is None:
            self.state = np.zeros(4)
        else:
            self.state = np.array(initial_state, dtype=np.float64, copy=True)

        return self.state.copy()
        
    # Update the state of the simulator based on the action taken
    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)

        self.state = self.A @ self.state + self.B @ action

        return self.state.copy()

    # Get the current state of the simulator
    def get_state(self):
        return self.state.copy()


if __name__ == "__main__":
    simulator = Simulator(dt=0.1)

    simulator.reset([0, 0, 0, 0])

    trajectory = [simulator.get_state()]

    for i in range(100):
        t = i * simulator.dt

        action = np.array([
            np.cos(t),
            np.sin(t)
        ])

        next_state = simulator.step(action)

        trajectory.append(next_state)

    trajectory = np.array(trajectory)

    print(trajectory.shape)
    print(trajectory[-1])
        

