import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config import Config, load_config
from environment import NavigationEnv
from replay_buffer import ReplayBuffer
from world_model import WorldModel
from mpc_agent import MPCAgent
from dispatcher import Dispatcher
from logger_viz import Logger, Visualizer, SuccessLogger


def train(config: Config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] State dim: {config.state_dim}")

    np.random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.training.seed)

    Path(config.training.log_dir).mkdir(parents=True, exist_ok=True)
    Path(config.training.model_dir).mkdir(parents=True, exist_ok=True)
    if config.visualization.save_plots:
        Path(config.visualization.plot_dir).mkdir(parents=True, exist_ok=True)

    env = NavigationEnv(config)
    replay_buffer = ReplayBuffer(
        capacity=config.replay_buffer.capacity,
        state_dim=config.state_dim,
        min_size=config.replay_buffer.min_size,
    )
    world_model = WorldModel(config, device)

    best_model_path = os.path.join(
        config.training.model_dir, "best_model.pt"
    )
    if config.world_model.load_best_model and os.path.exists(best_model_path):
        world_model.load(best_model_path)

    mpc_agent = MPCAgent(config, world_model, device)
    dispatcher = Dispatcher(config, world_model)

    logger = Logger(config.training.log_dir)
    visualizer = Visualizer(
        config.visualization.plot_dir,
        config.visualization.save_plots,
    )
    success_logger = SuccessLogger(config.training.log_dir)

    total_steps = 0
    total_successes = 0
    best_avg_reward = -float("inf")

    print(f"\n{'=' * 70}")
    print(f"  TRAINING START")
    print(f"{'=' * 70}")
    print(f"  Episodes:     {config.training.num_episodes}")
    print(f"  Max steps/ep: {config.environment.max_steps}")
    print(f"  Buffer min:   {config.replay_buffer.min_size}")
    print(f"  Grid:         {config.environment.grid_size}×{config.environment.grid_size}")
    print(f"  Robot radius: {config.robot.radius} m")
    print(f"{'=' * 70}\n")

    for episode in range(1, config.training.num_episodes + 1):
        episode_start_time = time.time()

        state, info = env.reset(seed=config.training.seed + episode)

        logger.set_episode_env_data(
            grid=env.get_static_map(),
            goal=env.get_goal(),
            dynamic_objects=env.dynamic_objects,
            cell_size=env.cell_size,
            grid_size=env.grid_size,
            robot_radius=env.robot_radius,
            goal_radius=env.goal_radius,
        )

        episode_reward = 0.0
        episode_steps = 0

        dispatcher.initialize_planners(
            static_map=env.get_static_map(),
            goal=env.get_goal(),
            robot_limits=env.get_robot_limits(),
        )
        dispatcher.reset_stats()

        done = False
        while not done:
            action = mpc_agent.select_action(state, explore=True)

            robot_state = env.get_robot_state_raw()
            v, omega, penalty = dispatcher.dispatch(action, robot_state)

            env.set_velocity(v, omega)
            next_state, reward, terminated, truncated, info = env.step(action)
            reward += penalty

            done = terminated or truncated
            replay_buffer.add(state, action, next_state, reward, done)

            model_error = 0.0
            if replay_buffer.is_ready():
                dispatcher.update_safety(state, action, next_state)
                model_error = dispatcher.get_current_error()
                logger.log_model_error(model_error)

            logger.log_step(
                robot_pos=info["robot_pos"],
                action=action,
                reward=reward,
                velocity=(v, omega),
                d_goal=info["d_goal"],
                model_error=model_error,
            )

            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            state = next_state

            if (total_steps % config.training.update_every_k_steps == 0
                    and replay_buffer.is_ready()):
                for _ in range(config.training.num_updates_per_step):
                    batch = replay_buffer.sample_sequences(
                        batch_size=config.world_model.batch_size,
                        seq_length=config.world_model.sequence_length,
                        device=device,
                    )
                    if batch is not None:
                        metrics = world_model.train_step(batch)
                        logger.log_model_update(metrics)

        mpc_agent.decay_epsilon()

        dispatcher_stats = dispatcher.get_stats()
        is_success = info.get("goal_reached", False)
        is_collision = info.get("collision", False)

        episode_data = logger.log_episode_end(
            total_reward=episode_reward,
            length=episode_steps,
            success=is_success,
            collision=is_collision,
            dispatcher_stats=dispatcher_stats,
        )

        logger.print_episode_summary(episode)

        if is_success:
            total_successes += 1
            success_logger.log_success(episode, episode_data)

            if config.visualization.enabled:
                viz_path = visualizer.plot_success_detail(
                    episode_data, episode
                )
                if viz_path:
                    print(f"    [VIZ] Success detail: {viz_path}")

            _print_success_details(episode, episode_data, total_successes)

        if (config.visualization.enabled
                and episode % config.visualization.render_every == 0):
            if not is_success:
                if config.visualization.save_plots:
                    visualizer.plot_success_detail(episode_data, episode)

        if episode % config.training.eval_every == 0:
            visualizer.plot_training_curves(logger, episode)
            visualizer.plot_planner_distribution(
                logger.planner_selections, episode
            )
            logger.save_logs()

            _print_training_stats(
                episode, logger, total_successes, total_steps
            )

        if episode % config.training.save_every == 0:
            model_path = os.path.join(
                config.training.model_dir,
                f"world_model_ep{episode:05d}.pt",
            )
            world_model.save(model_path)
            print(f"    [SAVE] {model_path}")

        window = min(50, len(logger.episode_rewards))
        if window > 0:
            avg_reward = np.mean(logger.episode_rewards[-window:])
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                best_path = os.path.join(
                    config.training.model_dir, "best_model.pt"
                )
                world_model.save(best_path)

    print(f"\n{'=' * 70}")
    print(f"  TRAINING COMPLETE")
    print(f"{'=' * 70}")

    final_path = os.path.join(config.training.model_dir, "final_model.pt")
    world_model.save(final_path)
    logger.save_logs()

    visualizer.plot_training_curves(logger, config.training.num_episodes)
    visualizer.plot_planner_distribution(
        logger.planner_selections, config.training.num_episodes
    )

    _print_final_stats(logger, total_successes, total_steps)

    print(f"\n  Model:  {final_path}")
    print(f"  Logs:   {config.training.log_dir}/")
    print(f"  Plots:  {config.visualization.plot_dir}/")
    print(f"  Success details: {config.training.log_dir}/successes.txt")
    print(f"{'=' * 70}")


def _print_success_details(
    episode: int,
    episode_data: dict,
    total_successes: int,
):
    """Выводит подробности успешного эпизода в консоль."""
    from collections import defaultdict

    traj = episode_data["trajectory"]
    planners = episode_data["planners_used"]

    path_len = 0.0
    for i in range(1, len(traj)):
        dx = traj[i][0] - traj[i - 1][0]
        dy = traj[i][1] - traj[i - 1][1]
        path_len += (dx * dx + dy * dy) ** 0.5

    start = traj[0] if traj else (0, 0)
    goal = episode_data["goal_pos"]
    straight = ((start[0] - goal[0]) ** 2 + (start[1] - goal[1]) ** 2) ** 0.5
    efficiency = (straight / path_len * 100) if path_len > 0 else 0

    sequence = []
    if planners:
        prev = planners[0]
        from logger_viz import PLANNER_NAMES
        sequence.append(PLANNER_NAMES.get(prev, f"#{prev}"))
        for p in planners[1:]:
            if p != prev:
                sequence.append(PLANNER_NAMES.get(p, f"#{p}"))
                prev = p

    usage = defaultdict(int)
    for p in planners:
        usage[p] += 1

    from logger_viz import PLANNER_NAMES as PN
    usage_parts = [f"{PN.get(k, '?')}:{v}" for k, v in sorted(usage.items())]

    print(f"    ╔══ SUCCESS #{total_successes} (ep {episode}) ══╗")
    print(f"    ║ Path: {path_len:.1f}m  "
          f"Straight: {straight:.1f}m  "
          f"Efficiency: {efficiency:.0f}%")
    print(f"    ║ Planners: {' → '.join(sequence)}")
    print(f"    ║ Usage: {', '.join(usage_parts)}")
    print(f"    ║ Reward: {episode_data['total_reward']:.1f}")
    print(f"    ╚{'═' * 50}╝")


def _print_training_stats(
    episode: int,
    logger: Logger,
    total_successes: int,
    total_steps: int,
):
    w = min(50, len(logger.episode_rewards))
    if w == 0:
        return

    avg_r = np.mean(logger.episode_rewards[-w:])
    avg_l = np.mean(logger.episode_lengths[-w:])
    sr = np.mean([int(s) for s in logger.episode_successes[-w:]])
    cr = np.mean([int(c) for c in logger.episode_collisions[-w:]])

    print(f"\n  ── Stats @ ep {episode} ──")
    print(f"  Total successes: {total_successes}")
    print(f"  Total steps:     {total_steps}")
    print(f"  Avg reward (50): {avg_r:.2f}")
    print(f"  Avg length (50): {avg_l:.1f}")
    print(f"  Success rate:    {sr:.2%}")
    print(f"  Collision rate:  {cr:.2%}")

    if logger.model_losses:
        last = logger.model_losses[-1]
        print(f"  Last model loss: {last.get('total_loss', 0):.4f}")

    print()


def _print_final_stats(
    logger: Logger,
    total_successes: int,
    total_steps: int,
):
    if not logger.episode_rewards:
        print("  No episodes completed.")
        return

    n = len(logger.episode_rewards)
    w = min(50, n)

    print(f"\n  ── Final Statistics ──")
    print(f"  Total episodes:      {n}")
    print(f"  Total steps:         {total_steps}")
    print(f"  Total successes:     {total_successes} ({total_successes / n:.1%})")
    print(f"  Avg reward (all):    {np.mean(logger.episode_rewards):.2f}")
    print(f"  Avg reward (last50): {np.mean(logger.episode_rewards[-w:]):.2f}")
    print(f"  Success rate (50):   "
          f"{np.mean([int(s) for s in logger.episode_successes[-w:]]):.2%}")
    print(f"  Collision rate (50): "
          f"{np.mean([int(c) for c in logger.episode_collisions[-w:]]):.2%}")
    print(f"  Avg length (50):     {np.mean(logger.episode_lengths[-w:]):.1f}")

    best_idx = int(np.argmax(logger.episode_rewards))
    print(f"  Best episode:        {best_idx + 1} "
          f"(R={logger.episode_rewards[best_idx]:.1f})")

    from collections import defaultdict
    all_usage = defaultdict(int)
    for sels in logger.planner_selections:
        for p in sels:
            all_usage[p] += 1

    total_sel = sum(all_usage.values())
    if total_sel > 0:
        from logger_viz import PLANNER_NAMES as PN
        print(f"\n  ── Planner Usage (all episodes) ──")
        for i in range(5):
            cnt = all_usage.get(i, 0)
            pct = cnt / total_sel * 100
            print(f"    {PN.get(i, '?'):<10}: {cnt:>7} ({pct:>5.1f}%)")
