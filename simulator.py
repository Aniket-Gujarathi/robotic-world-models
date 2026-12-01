from matplotlib import image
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

    def render(self, image_size=64, world_limit=10.0):
        image = np.zeros((image_size, image_size), dtype=np.float32)

        x, y = self.state[:2]
        # Convert world coordinates to pixel coordinates
        # Normalize the world coordinates to [0, 1] range and then scale to image size
        u = (x + world_limit) / (2 * world_limit)
        v = (world_limit - y) / (2 * world_limit) # because image y axis points downwards

        u = int(round(u * (image_size - 1)))
        v = int(round(v * (image_size - 1)))

        # Draw the robot
        radius = 2

        yy, xx = np.ogrid[:image_size, :image_size]
        sigma = 1.5

        distance_squared = (xx - u)**2 + (yy - v)**2

        image = np.exp(
            -distance_squared / (2 * sigma**2)
        )

        return image.astype(np.float32)




# Generate a trajectory given an initial state and a sequence of actions
def generate_trajectory(simulator, initial_state, actions):
    num_steps = len(actions)
    trajectory = np.zeros((num_steps + 1, 4))
    trajectory[0] = simulator.reset(initial_state)
    for i, action in enumerate(actions):
        trajectory[i + 1] = simulator.step(action)
    return trajectory


if __name__ == "__main__":
    simulator = Simulator(dt=0.1)

    simulator.reset([0, 0, 0, 0])
    num_steps = 100

    t = np.arange(num_steps) * simulator.dt
    actions = np.column_stack([np.cos(t), np.sin(t)])

    trajectory = generate_trajectory(simulator, [0, 0, 0, 0], actions)
   
    print(trajectory.shape)
    print(trajectory[-1])
        

