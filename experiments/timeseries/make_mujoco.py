"""MuJoCo table of the Diffusion-TS protocol: 10,000 windows of 24 steps, 14 features (hopper
positions and velocities), generated exactly as Utils/Data_utils/mujoco_dataset.py (seed 123)."""
import os, sys
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
from dm_control import suite

n, window, dim, seed = 10000, 24, 14, 123
env = suite.load('hopper', 'stand')
physics = env.physics
np.random.seed(seed)
data = np.zeros((n, window, dim))
for i in range(n):
    with physics.reset_context():
        physics.data.qpos[:2] = np.random.uniform(0, 0.5, size=2)
        physics.data.qpos[2:] = np.random.uniform(-2, 2, size=physics.data.qpos[2:].shape)
        physics.data.qvel[:] = np.random.uniform(-5, 5, size=physics.data.qvel.shape)
    for t in range(window):
        data[i, t, :dim // 2] = physics.data.qpos
        data[i, t, dim // 2:] = physics.data.qvel
        physics.step()
np.save(sys.argv[1], data)
print(data.shape, data.min(), data.max())
