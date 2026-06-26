import argparse
import os
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPL_CACHE_DIR = PROJECT_ROOT / ".cache" / "matplotlib"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))
os.environ.setdefault("MUJOCO_GL", "glfw")

from stable_baselines3 import PPO

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ur5


def resolve_model_path(model_path_arg):
    model_path = Path(model_path_arg)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path

    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件: {model_path}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description="评估训练好的机械臂夹爪 PPO 模型。")
    parser.add_argument("--env-id", default="MyUr5eCatch-v0")
    parser.add_argument(
        "--model-path",
        required=True,
        help="要加载的 SB3 模型路径，例如 runs/ppo_10k/models/best_model.zip。",
    )
    parser.add_argument("--episodes", type=int, default=5, help="评估 episode 数量。")
    parser.add_argument("--seed", type=int, default=123, help="评估随机种子。")
    parser.add_argument("--render", action="store_true", help="打开 MuJoCo viewer。")
    parser.add_argument("--sleep", type=float, default=0.03, help="渲染时每步暂停时间。")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model_path)

    render_mode = "human" if args.render else None
    env = gym.make(args.env_id, render_mode=render_mode)
    model = PPO.load(str(model_path))

    print("env_id:", args.env_id)
    print("model_path:", model_path)
    print("episodes:", args.episodes)
    print("render:", args.render)

    episode_rewards = []
    final_distances = []
    successes = []

    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        episode_reward = 0.0
        final_info = info
        step_count = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            episode_reward += float(reward)
            final_info = info
            step_count += 1
            done = terminated or truncated

            if args.render and args.sleep > 0:
                time.sleep(args.sleep)

        final_distance = float(final_info["distance"])
        is_success = float(final_info["is_success"])

        episode_rewards.append(episode_reward)
        final_distances.append(final_distance)
        successes.append(is_success)

        print(
            f"episode={episode} "
            f"steps={step_count} "
            f"reward={episode_reward:.3f} "
            f"final_distance={final_distance:.4f} "
            f"success={is_success:.0f}"
        )

    print("\n评估汇总")
    print("mean_reward:", f"{np.mean(episode_rewards):.3f}")
    print("mean_final_distance:", f"{np.mean(final_distances):.4f}")
    print("success_rate:", f"{np.mean(successes):.3f}")

    env.close()


if __name__ == "__main__":
    main()
