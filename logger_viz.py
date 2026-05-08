"""
Модуль логирования и визуализации.
Поддерживает:
- Логирование метрик обучения
- Визуализация траекторий
- Визуализация выбора планировщиков
- Графики ошибки модели
"""

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")  # Бекенд без GUI
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARNING] matplotlib not found. Visualization disabled.")


class Logger:
    """
    Логгер для записи метрик обучения и данных эпизодов.
    """

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Метрики по эпизодам
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_successes: List[bool] = []
        self.episode_collisions: List[bool] = []

        # Метрики обучения модели
        self.model_losses: List[Dict[str, float]] = []
        self.model_errors: List[float] = []

        # Метрики планировщиков
        self.planner_selections: List[List[int]] = []
        self.planner_stats: List[Dict] = []

        # Текущий эпизод
        self._current_trajectory: List[Tuple[float, float]] = []
        self._current_planners: List[int] = []
        self._current_rewards: List[float] = []
        self._current_errors: List[float] = []

    def log_step(
        self,
        robot_pos: Tuple[float, float, float],
        action: int,
        reward: float,
        model_error: float = 0.0,
    ):
        """Логирует один шаг эпизода."""
        self._current_trajectory.append((robot_pos[0], robot_pos[1]))
        self._current_planners.append(action)
        self._current_rewards.append(reward)
        self._current_errors.append(model_error)

    def log_episode_end(
        self,
        total_reward: float,
        length: int,
        success: bool,
        collision: bool,
        dispatcher_stats: Dict,
    ):
        """Логирует окончание эпизода."""
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(length)
        self.episode_successes.append(success)
        self.episode_collisions.append(collision)
        self.planner_stats.append(dispatcher_stats)

        self.planner_selections.append(list(self._current_planners))

        # Сбрасываем текущие данные
        self._current_trajectory = []
        self._current_planners = []
        self._current_rewards = []
        self._current_errors = []

    def log_model_update(self, metrics: Dict[str, float]):
        """Логирует метрики обновления модели мира."""
        self.model_losses.append(metrics)

    def log_model_error(self, error: float):
        """Логирует ошибку прогноза модели."""
        self.model_errors.append(error)

    def save_logs(self):
        """Сохраняет логи в файл."""
        log_data = {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_successes": [int(s) for s in self.episode_successes],
            "episode_collisions": [int(c) for c in self.episode_collisions],
            "model_losses": self.model_losses[-100:],  # Последние 100
            "planner_stats": self.planner_stats[-100:],
        }

        with open(self.log_dir / "training_log.json", "w") as f:
            json.dump(log_data, f, indent=2, default=str)

    def print_episode_summary(self, episode: int):
        """Выводит сводку по последнему эпизоду."""
        if not self.episode_rewards:
            return

        reward = self.episode_rewards[-1]
        length = self.episode_lengths[-1]
        success = self.episode_successes[-1]
        collision = self.episode_collisions[-1]

        # Скользящие средние
        window = min(50, len(self.episode_rewards))
        avg_reward = np.mean(self.episode_rewards[-window:])
        avg_length = np.mean(self.episode_lengths[-window:])
        success_rate = np.mean(
            [int(s) for s in self.episode_successes[-window:]]
        )

        stats = self.planner_stats[-1] if self.planner_stats else {}

        print(
            f"Episode {episode:4d} | "
            f"R: {reward:7.1f} | "
            f"Len: {length:4d} | "
            f"Success: {success} | "
            f"Coll: {collision} | "
            f"AvgR(50): {avg_reward:7.1f} | "
            f"SR(50): {success_rate:.2f} | "
            f"Planner: {stats.get('current_planner', 'N/A')} | "
            f"Safe: {stats.get('safe_mode', False)} | "
            f"Err: {stats.get('avg_model_error', 0.0):.4f}"
        )


class Visualizer:
    """
    Визуализатор для отображения траекторий, выбора планировщиков
    и метрик обучения.
    """

    PLANNER_COLORS = {
        0: "blue",      # A*
        1: "green",     # D* Lite
        2: "orange",    # RRT*
        3: "red",       # DWA
        4: "purple",    # TEB
    }

    PLANNER_NAMES = {
        0: "A*",
        1: "D* Lite",
        2: "RRT*",
        3: "DWA",
        4: "TEB",
    }

    def __init__(self, plot_dir: str = "plots", save_plots: bool = True):
        self.plot_dir = Path(plot_dir)
        self.save_plots = save_plots
        if save_plots:
            self.plot_dir.mkdir(parents=True, exist_ok=True)

    def plot_trajectory(
        self,
        grid: np.ndarray,
        trajectory: List[Tuple[float, float]],
        planners_used: List[int],
        goal: Tuple[float, float],
        cell_size: float,
        episode: int,
        title: str = "",
    ):
        """
        Визуализирует траекторию робота на карте с цветовой кодировкой
        по используемому планировщику.
        """
        if not HAS_MATPLOTLIB:
            return

        fig, ax = plt.subplots(1, 1, figsize=(10, 10))

        # Карта
        display_grid = np.zeros_like(grid, dtype=float)
        display_grid[grid == 0] = 1.0   # Свободно — белый
        display_grid[grid == 1] = 0.3   # Стены — тёмно-серый
        display_grid[grid == 2] = 0.6   # Препятствия — серый

        ax.imshow(display_grid, cmap="gray", origin="upper",
                  extent=[0, grid.shape[1] * cell_size,
                          grid.shape[0] * cell_size, 0])

        # Траектория с цветовой кодировкой
        if len(trajectory) > 1:
            for i in range(len(trajectory) - 1):
                planner_idx = planners_used[i] if i < len(planners_used) else 3
                color = self.PLANNER_COLORS.get(planner_idx, "gray")
                x0, y0 = trajectory[i]
                x1, y1 = trajectory[i + 1]
                ax.plot([x0, x1], [y0, y1], color=color, linewidth=1.5,
                        alpha=0.8)

        # Начальная позиция
        if trajectory:
            ax.plot(trajectory[0][0], trajectory[0][1], "go",
                    markersize=12, label="Start", zorder=5)
            ax.plot(trajectory[-1][0], trajectory[-1][1], "bs",
                    markersize=10, label="End", zorder=5)

        # Цель
        ax.plot(goal[0], goal[1], "r*", markersize=15, label="Goal",
                zorder=5)

        # Легенда планировщиков
        legend_patches = [
            mpatches.Patch(
                color=self.PLANNER_COLORS[i],
                label=self.PLANNER_NAMES[i]
            )
            for i in range(5)
        ]
        ax.legend(handles=legend_patches, loc="upper right", fontsize=8)

        ax.set_title(f"Episode {episode} {title}")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_aspect("equal")

        if self.save_plots:
            fig.savefig(
                self.plot_dir / f"trajectory_ep{episode:04d}.png",
                dpi=100, bbox_inches="tight"
            )
        plt.close(fig)

    def plot_training_curves(self, logger: Logger, episode: int):
        """
        Строит графики обучения: награды, длины эпизодов, success rate,
        ошибки модели.
        """
        if not HAS_MATPLOTLIB:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        # 1. Награды по эпизодам
        ax = axes[0, 0]
        rewards = logger.episode_rewards
        if rewards:
            ax.plot(rewards, alpha=0.3, color="blue")
            # Скользящее среднее
            if len(rewards) >= 10:
                window = min(50, len(rewards))
                smoothed = np.convolve(
                    rewards, np.ones(window) / window, mode="valid"
                )
                ax.plot(range(window - 1, len(rewards)), smoothed,
                        color="blue", linewidth=2)
            ax.set_title("Episode Reward")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Reward")
            ax.grid(True, alpha=0.3)

        # 2. Длины эпизодов
        ax = axes[0, 1]
        lengths = logger.episode_lengths
        if lengths:
            ax.plot(lengths, alpha=0.3, color="green")
            if len(lengths) >= 10:
                window = min(50, len(lengths))
                smoothed = np.convolve(
                    lengths, np.ones(window) / window, mode="valid"
                )
                ax.plot(range(window - 1, len(lengths)), smoothed,
                        color="green", linewidth=2)
            ax.set_title("Episode Length")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Steps")
            ax.grid(True, alpha=0.3)

        # 3. Success rate
        ax = axes[0, 2]
        successes = [int(s) for s in logger.episode_successes]
        if successes:
            window = min(50, len(successes))
            if len(successes) >= window:
                rates = [
                    np.mean(successes[max(0, i - window):i + 1])
                    for i in range(len(successes))
                ]
                ax.plot(rates, color="red", linewidth=2)
            ax.set_title("Success Rate (sliding window)")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Rate")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)

        # 4. Потери модели
        ax = axes[1, 0]
        if logger.model_losses:
            total_losses = [m.get("total_loss", 0) for m in logger.model_losses]
            ax.plot(total_losses, alpha=0.5, color="purple")
            if len(total_losses) >= 10:
                window = min(50, len(total_losses))
                smoothed = np.convolve(
                    total_losses, np.ones(window) / window, mode="valid"
                )
                ax.plot(range(window - 1, len(total_losses)), smoothed,
                        color="purple", linewidth=2)
            ax.set_title("World Model Loss")
            ax.set_xlabel("Update")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)

        # 5. Ошибка прогноза модели
        ax = axes[1, 1]
        if logger.model_errors:
            ax.plot(logger.model_errors, alpha=0.3, color="orange")
            if len(logger.model_errors) >= 10:
                window = min(100, len(logger.model_errors))
                smoothed = np.convolve(
                    logger.model_errors,
                    np.ones(window) / window, mode="valid"
                )
                ax.plot(range(window - 1, len(logger.model_errors)),
                        smoothed, color="orange", linewidth=2)
            ax.set_title("Model Prediction Error")
            ax.set_xlabel("Step")
            ax.set_ylabel("Error")
            ax.grid(True, alpha=0.3)

        # 6. Использование планировщиков
        ax = axes[1, 2]
        if logger.planner_stats:
            usage_data = defaultdict(list)
            for stats in logger.planner_stats:
                usage = stats.get("planner_usage", {})
                for i in range(5):
                    usage_data[i].append(usage.get(i, 0))

            bottom = np.zeros(len(logger.planner_stats))
            for i in range(5):
                values = np.array(usage_data[i], dtype=float)
                ax.bar(
                    range(len(values)), values, bottom=bottom,
                    color=self.PLANNER_COLORS[i],
                    label=self.PLANNER_NAMES[i],
                    alpha=0.7, width=1.0
                )
                bottom += values

            ax.set_title("Planner Usage per Episode")
            ax.set_xlabel("Episode")
            ax.set_ylabel("Steps")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if self.save_plots:
            fig.savefig(
                self.plot_dir / f"training_curves_ep{episode:04d}.png",
                dpi=100, bbox_inches="tight"
            )
        plt.close(fig)

    def plot_planner_distribution(
        self,
        planner_selections: List[List[int]],
        episode: int,
    ):
        """Строит распределение использования планировщиков по эпизодам."""
        if not HAS_MATPLOTLIB or not planner_selections:
            return

        fig, ax = plt.subplots(figsize=(10, 5))

        counts = defaultdict(int)
        for ep_planners in planner_selections[-100:]:
            for p in ep_planners:
                counts[p] += 1

        total = sum(counts.values())
        if total == 0:
            plt.close(fig)
            return

        names = [self.PLANNER_NAMES[i] for i in range(5)]
        values = [counts.get(i, 0) / total * 100 for i in range(5)]
        colors = [self.PLANNER_COLORS[i] for i in range(5)]

        bars = ax.bar(names, values, color=colors, alpha=0.8)

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=10
            )

        ax.set_title(f"Planner Distribution (last 100 episodes, ep {episode})")
        ax.set_ylabel("Usage (%)")
        ax.set_ylim(0, max(values) * 1.2 + 5)
        ax.grid(True, alpha=0.3, axis="y")

        if self.save_plots:
            fig.savefig(
                self.plot_dir / f"planner_dist_ep{episode:04d}.png",
                dpi=100, bbox_inches="tight"
            )
        plt.close(fig)
