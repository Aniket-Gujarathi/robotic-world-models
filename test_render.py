import matplotlib.pyplot as plt

from simulator import Simulator


simulator = Simulator(dt=0.1)

simulator.reset([3, 4, 0, 0])

image = simulator.render()

print("Image shape:", image.shape)

plt.imshow(image, cmap="gray", vmin=0, vmax=1)
plt.title("Robot Observation")
plt.show()