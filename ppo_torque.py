import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from envs import RoBots

EPISODE_STEPS = 200


def collect_torque(model_path, reward_type):
    env = RoBots(reward_type=reward_type, render=False)
    model = PPO.load(model_path, env=env)

    obs, _ = env.reset()
    torques = []

    for _ in range(EPISODE_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        torque = float(action[0])

        obs, _, term, trunc, _ = env.step(action)
        torques.append(torque)

        if term or trunc:
            break

    env.close()
    return np.array(torques)


# -------- COLLECT DATA --------
torque_cos = collect_torque(model_path="models/ppo/ppo_cos",reward_type= "cos")
torque_shp = collect_torque(model_path="models/ppo/ppo_shaped",reward_type= "shaped")

# -------- PLOT --------
plt.figure(figsize=(8, 4))
plt.plot(torque_cos, label="Cos Reward")
plt.plot(torque_shp, label="Shaped Reward")

plt.xlabel("Time Step")
plt.ylabel("Torque")
plt.title("Torque vs Time (Random Initial Angle)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------- VARIANCE --------
print("Torque variance (COS):", np.var(torque_cos))
print("Torque variance (SHAPED):", np.var(torque_shp))
