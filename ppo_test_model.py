import sys, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from envs import RoBots
import numpy as np
from stable_baselines3 import PPO

N_EPISODES = 20

def evaluate(model_path, reward_type):
    env = RoBots(reward_type=reward_type, render=False)
    model = PPO.load(model_path, env=env)

    episode_rewards = []
    episode_lengths = []

    for ep in range(N_EPISODES):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            total_reward += reward
            steps += 1

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)

    env.close()
    return episode_rewards, episode_lengths


# ---------- TEST ----------
if __name__ == "__main__":
    print("Test dosyası çalıştı ✅")

    cos_rewards, cos_lengths = evaluate(
    model_path="models/ppo/ppo_cos",
    reward_type="cos"
)

    shaped_rewards, shaped_lengths = evaluate(
    model_path="models/ppo/ppo_shaped",
    reward_type="shaped"
)


    print("\n=== COS REWARD MODEL ===")
    print("Mean reward:", np.mean(cos_rewards))
    print("Std reward :", np.std(cos_rewards))
    print("Mean length:", np.mean(cos_lengths))

    print("\n=== SHAPED REWARD MODEL ===")
    print("Mean reward:", np.mean(shaped_rewards))
    print("Std reward :", np.std(shaped_rewards))
    print("Mean length:", np.mean(shaped_lengths))

    import matplotlib.pyplot as plt
    from stable_baselines3.common.results_plotter import load_results, ts2xy

    x_cos, y_cos = ts2xy(load_results("logs/cos"), "timesteps")
    x_shp, y_shp = ts2xy(load_results("logs/shaped"), "timesteps")

    plt.figure()
    plt.plot(x_cos, y_cos, label="Cos Reward")
    plt.plot(x_shp, y_shp, label="Shaped Reward")

    plt.xlabel("Timesteps")
    plt.ylabel("Episode Reward")
    plt.title("Training Reward Curve")
    plt.legend()
    plt.grid(True)
    plt.show()

# import matplotlib.pyplot as plt
# import numpy as np

# labels = ["Cos Reward", "Shaped Reward"]
# mean_rewards = [np.mean(cos_rewards), np.mean(shaped_rewards)]
# std_rewards = [np.std(cos_rewards), np.std(shaped_rewards)]

# plt.bar(labels, mean_rewards, yerr=std_rewards)
# plt.ylabel("Episode Reward")
# plt.title("PPO Reward Comparison")
# plt.show()
