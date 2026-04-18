from stable_baselines3 import PPO

from env import PathFindingEnv


def train_model():
    env = PathFindingEnv(
        grid_size=20,
        static_obstacle_ratio=0.2,
        dynamic_obstacle_count=5
    )

    model = PPO("MlpPolicy", env, verbose=1, device='cpu')
    model.learn(total_timesteps=50000)

    return model


def test_model(model):
    env = PathFindingEnv(
        grid_size=20,
        static_obstacle_ratio=0.2,
        dynamic_obstacle_count=5
    )
    obs, _ = env.reset()

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

    print(f"Episode finished in {env.steps} steps")
    print(f"Final position: {env.current_pos}, Goal: {env.goal}")
    print(f"Success: {env.current_pos == env.goal}")
    print(f"Static obstacles: {len(env.obstacle_manager.get_static_positions())}")
    print(f"Dynamic obstacles: {len(env.obstacle_manager.get_dynamic_obstacles())}")

    env.render()

    return env


if __name__ == "__main__":
    model = train_model()
    test_env = test_model(model)
