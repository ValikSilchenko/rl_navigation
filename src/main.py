import logging
import math

from stable_baselines3 import PPO

from env import PathFindingEnv
from src.log import setup_logging

MODEL_USE_DEVICE = 'cpu'


def train_model(total_timesteps: int = 50_000):
    env = PathFindingEnv(
        world_size=15.0,
        num_lidar_rays=36,
        lidar_range=5.0,
        dt=0.2,
        max_episode_time=90.0,
    )

    model = PPO(
        "MlpPolicy", env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        ent_coef=0.01,
        device=MODEL_USE_DEVICE,
    )

    model.learn(total_timesteps=total_timesteps)

    return model, env


def test_model(model, env=None):
    if env is None:
        env = PathFindingEnv(
            world_size=15.0,
            num_static=0,
            num_dynamic=0,
            num_lidar_rays=36,
            lidar_range=5.0,
            max_episode_time=90.0,
        )

    obs, _ = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

    dist = math.sqrt((env.agent.x - env.goal[0]) ** 2 +
                     (env.agent.y - env.goal[1]) ** 2)

    print(f"\n{'=' * 50}")
    print(f"Episode finished:")
    print(f"  Time: {env.time_elapsed:.1f}s")
    print(f"  Final distance to goal: {dist:.3f}")
    print(f"  Goal reached: {dist < env.agent_radius + 0.3}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Path length: {len(env.path_history)} waypoints")
    print(f"{'=' * 50}")

    env.render()
    return env


if __name__ == "__main__":
    setup_logging(level=logging.DEBUG)
    model, _ = train_model(total_timesteps=2000)
    test_env = test_model(model)