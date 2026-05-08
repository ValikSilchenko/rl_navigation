"""
Основной цикл обучения гибридной системы навигации.
Реализует полный pipeline: среда -> агент (MPC) -> диспетчер -> планировщик ->
среда -> буфер -> обучение модели мира.
"""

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
from logger_viz import Logger, Visualizer


def train(config: Config):
    """
    Основной цикл обучения.

    Args:
        config: конфигурация системы
    """
    # Устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] State dimension: {config.state_dim}")

    # Установка seed
    np.random.seed(config.training.seed)
    torch.manual_seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.training.seed)

    # Создание директорий
    Path(config.training.log_dir).mkdir(parents=True, exist_ok=True)
    Path(config.training.model_dir).mkdir(parents=True, exist_ok=True)
    if config.visualization.save_plots:
        Path(config.visualization.plot_dir).mkdir(parents=True, exist_ok=True)

    # Инициализация компонентов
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

    # Счётчики
    total_steps = 0
    best_avg_reward = -float("inf")

    print("[INFO] Starting training...")
    print(f"[INFO] Num episodes: {config.training.num_episodes}")
    print(f"[INFO] Max steps per episode: {config.environment.max_steps}")
    print(f"[INFO] Buffer min size: {config.replay_buffer.min_size}")
    print("=" * 80)

    for episode in range(1, config.training.num_episodes + 1):
        episode_start_time = time.time()

        # Сброс среды
        seed = config.training.seed
        if not config.training.use_one_seed:
            seed += episode

        state, info = env.reset(seed=seed)
        episode_reward = 0.0
        episode_steps = 0

        # Инициализация планировщиков для новой карты
        dispatcher.initialize_planners(
            static_map=env.get_static_map(),
            goal=env.get_goal(),
            robot_limits=env.get_robot_limits(),
        )
        dispatcher.reset_stats()

        # Хранение данных эпизода для визуализации
        episode_trajectory = []
        episode_planners = []

        done = False
        while not done:
            # 1. Агент (MPC) выбирает действие
            explore = replay_buffer.is_ready()  # Исследование после наполнения буфера
            action = mpc_agent.select_action(state, explore=False)

            # 2. Диспетчер запускает планировщик
            robot_state = env.get_robot_state_raw()
            v, omega, penalty = dispatcher.dispatch(action, robot_state)

            # 3. Устанавливаем скорость и делаем шаг среды
            env.set_velocity(v, omega)
            next_state, reward, terminated, truncated, info = env.step(action)

            # Добавляем штраф диспетчера к вознаграждению
            reward += penalty

            # 4. Сохранение в буфер
            done = terminated or truncated
            replay_buffer.add(state, action, next_state, reward, done)

            # 5. Обновление механизма безопасности
            if replay_buffer.is_ready():
                dispatcher.update_safety(state, action, next_state)
                error = dispatcher.get_current_error()
                logger.log_model_error(error)

            # Логирование шага
            logger.log_step(
                robot_pos=info["robot_pos"],
                action=action,
                reward=reward,
                model_error=dispatcher.get_current_error(),
            )
            episode_trajectory.append(
                (info["robot_pos"][0], info["robot_pos"][1])
            )
            episode_planners.append(action)

            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            state = next_state

            # 6. Обучение модели мира каждые K шагов
            if (total_steps % config.training.update_every_k_steps == 0
                    and replay_buffer.is_ready()):
                for _ in range(config.training.num_updates_per_step):
                    # Пытаемся семплировать последовательности
                    batch = replay_buffer.sample_sequences(
                        batch_size=config.world_model.batch_size,
                        seq_length=config.world_model.sequence_length,
                        device=device,
                    )
                    if batch is not None:
                        metrics = world_model.train_step(batch)
                        logger.log_model_update(metrics)

        # --- Конец эпизода ---

        # Decay epsilon
        mpc_agent.decay_epsilon()

        # Логирование
        dispatcher_stats = dispatcher.get_stats()
        logger.log_episode_end(
            total_reward=episode_reward,
            length=episode_steps,
            success=info.get("goal_reached", False),
            collision=info.get("collision", False),
            dispatcher_stats=dispatcher_stats,
        )

        # Вывод сводки
        logger.print_episode_summary(episode)

        # Визуализация
        if (config.visualization.enabled and
                episode % config.visualization.render_every == 0):
            visualizer.plot_trajectory(
                grid=env.get_static_map(),
                trajectory=episode_trajectory,
                planners_used=episode_planners,
                goal=env.get_goal(),
                cell_size=config.environment.cell_size,
                episode=episode,
            )

        # Графики обучения
        if episode % config.training.eval_every == 0:
            visualizer.plot_training_curves(logger, episode)
            visualizer.plot_planner_distribution(
                logger.planner_selections, episode
            )
            logger.save_logs()

        # Сохранение модели
        if episode % config.training.save_every == 0:
            model_path = os.path.join(
                config.training.model_dir,
                f"world_model_ep{episode:04d}.pt"
            )
            world_model.save(model_path)
            print(f"[INFO] Model saved to {model_path}")

        # Лучшая модель
        window = min(50, len(logger.episode_rewards))
        if window > 0:
            avg_reward = np.mean(logger.episode_rewards[-window:])
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                best_path = os.path.join(
                    config.training.model_dir, "best_model.pt"
                )
                world_model.save(best_path)

    # Финальное сохранение
    print("=" * 80)
    print("[INFO] Training complete!")
    final_path = os.path.join(config.training.model_dir, "final_model.pt")
    world_model.save(final_path)
    logger.save_logs()

    # Финальные графики
    visualizer.plot_training_curves(logger, config.training.num_episodes)
    visualizer.plot_planner_distribution(
        logger.planner_selections, config.training.num_episodes
    )

    print(f"[INFO] Final model saved to {final_path}")
    print(f"[INFO] Logs saved to {config.training.log_dir}")
    print(f"[INFO] Plots saved to {config.visualization.plot_dir}")

    # Итоговая статистика
    if logger.episode_rewards:
        print(f"\n--- Final Statistics ---")
        print(f"Total episodes: {len(logger.episode_rewards)}")
        print(f"Avg reward (last 50): {np.mean(logger.episode_rewards[-50:]):.2f}")
        print(f"Success rate (last 50): {np.mean([int(s) for s in logger.episode_successes[-50:]]):.2f}")
        print(f"Avg length (last 50): {np.mean(logger.episode_lengths[-50:]):.1f}")
        print(f"Best avg reward: {best_avg_reward:.2f}")
