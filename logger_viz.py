import json
import math
import os
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("[WARNING] matplotlib not found. Visualization disabled.")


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


class Logger:
    """Логгер для записи метрик обучения и данных эпизодов."""

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_successes: List[bool] = []
        self.episode_collisions: List[bool] = []

        self.model_losses: List[Dict[str, float]] = []
        self.model_errors: List[float] = []

        self.planner_selections: List[List[int]] = []
        self.planner_stats: List[Dict] = []

        self._ep_trajectory: List[Tuple[float, float]] = []
        self._ep_theta: List[float] = []
        self._ep_planners: List[int] = []
        self._ep_rewards: List[float] = []
        self._ep_errors: List[float] = []
        self._ep_velocities: List[Tuple[float, float]] = []
        self._ep_d_goal: List[float] = []
        self._ep_grid: Optional[np.ndarray] = None
        self._ep_goal: Optional[Tuple[float, float]] = None
        self._ep_dynamic_objects: List[Dict] = []
        self._ep_cell_size: float = 0.5
        self._ep_grid_size: int = 40
        self._ep_robot_radius: float = 0.3
        self._ep_goal_radius: float = 0.5

    def log_step(
        self,
        robot_pos: Tuple[float, float, float],
        action: int,
        reward: float,
        velocity: Tuple[float, float] = (0.0, 0.0),
        d_goal: float = 0.0,
        model_error: float = 0.0,
    ):
        """Логирует один шаг эпизода."""
        self._ep_trajectory.append((robot_pos[0], robot_pos[1]))
        self._ep_theta.append(robot_pos[2])
        self._ep_planners.append(action)
        self._ep_rewards.append(reward)
        self._ep_errors.append(model_error)
        self._ep_velocities.append(velocity)
        self._ep_d_goal.append(d_goal)

    def set_episode_env_data(
        self,
        grid: np.ndarray,
        goal: Tuple[float, float],
        dynamic_objects: List[Dict],
        cell_size: float,
        grid_size: int,
        robot_radius: float,
        goal_radius: float,
    ):
        self._ep_grid = grid.copy()
        self._ep_goal = goal
        self._ep_dynamic_objects = [
            {"x": o["x"], "y": o["y"], "vx": o["vx"], "vy": o["vy"]}
            for o in dynamic_objects
        ]
        self._ep_cell_size = cell_size
        self._ep_grid_size = grid_size
        self._ep_robot_radius = robot_radius
        self._ep_goal_radius = goal_radius

    def log_episode_end(
        self,
        total_reward: float,
        length: int,
        success: bool,
        collision: bool,
        dispatcher_stats: Dict,
    ) -> Dict[str, Any]:
        """
        Returns:
            dict с полными данными эпизода (для визуализации успешных).
        """
        self.episode_rewards.append(total_reward)
        self.episode_lengths.append(length)
        self.episode_successes.append(success)
        self.episode_collisions.append(collision)
        self.planner_stats.append(dispatcher_stats)
        self.planner_selections.append(list(self._ep_planners))

        episode_data = {
            "trajectory": list(self._ep_trajectory),
            "theta_list": list(self._ep_theta),
            "planners_used": list(self._ep_planners),
            "rewards": list(self._ep_rewards),
            "velocities": list(self._ep_velocities),
            "d_goal_list": list(self._ep_d_goal),
            "model_errors": list(self._ep_errors),
            "goal_reached": success,
            "collision": collision,
            "total_reward": total_reward,
            "steps": length,
            "grid": self._ep_grid.copy() if self._ep_grid is not None else None,
            "goal_pos": self._ep_goal,
            "dynamic_objects": list(self._ep_dynamic_objects),
            "cell_size": self._ep_cell_size,
            "grid_size": self._ep_grid_size,
            "robot_radius": self._ep_robot_radius,
            "goal_radius": self._ep_goal_radius,
            "dispatcher_stats": dispatcher_stats,
        }

        self._ep_trajectory = []
        self._ep_theta = []
        self._ep_planners = []
        self._ep_rewards = []
        self._ep_errors = []
        self._ep_velocities = []
        self._ep_d_goal = []

        return episode_data

    def log_model_update(self, metrics: Dict[str, float]):
        self.model_losses.append(metrics)

    def log_model_error(self, error: float):
        self.model_errors.append(error)

    def save_logs(self):
        log_data = {
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_successes": [int(s) for s in self.episode_successes],
            "episode_collisions": [int(c) for c in self.episode_collisions],
            "model_losses": self.model_losses[-200:],
            "planner_stats": self.planner_stats[-200:],
        }
        with open(self.log_dir / "training_log.json", "w") as f:
            json.dump(log_data, f, indent=2, default=str)

    def print_episode_summary(self, episode: int):
        if not self.episode_rewards:
            return

        reward = self.episode_rewards[-1]
        length = self.episode_lengths[-1]
        success = self.episode_successes[-1]
        collision = self.episode_collisions[-1]

        window = min(50, len(self.episode_rewards))
        avg_reward = np.mean(self.episode_rewards[-window:])
        success_rate = np.mean(
            [int(s) for s in self.episode_successes[-window:]]
        )

        stats = self.planner_stats[-1] if self.planner_stats else {}

        status = "✓GOAL" if success else ("✗COLL" if collision else "—TOUT")

        print(
            f"  Ep {episode:4d} | {status} | "
            f"R:{reward:7.1f} | "
            f"Len:{length:4d} | "
            f"AvgR:{avg_reward:7.1f} | "
            f"SR:{success_rate:.2f} | "
            f"Plan:{stats.get('current_planner', 'N/A'):>8s} | "
            f"Safe:{str(stats.get('safe_mode', False)):>5s} | "
            f"Err:{stats.get('avg_model_error', 0.0):.4f}"
        )


class Visualizer:
    def __init__(self, plot_dir: str = "plots", save_plots: bool = True):
        self.plot_dir = Path(plot_dir)
        self.save_plots = save_plots
        if save_plots:
            self.plot_dir.mkdir(parents=True, exist_ok=True)
            (self.plot_dir / "successes").mkdir(exist_ok=True)

    def _draw_map_with_trajectory(
        self,
        ax: plt.Axes,
        episode_data: Dict,
        title_extra: str = "",
    ):
        grid = episode_data["grid"]
        cs = episode_data["cell_size"]
        gs = episode_data["grid_size"]
        rr = episode_data["robot_radius"]
        traj = episode_data["trajectory"]
        planners = episode_data["planners_used"]

        if grid is None:
            ax.text(0.5, 0.5, "No map data", ha="center", va="center")
            return

        rgb = np.ones((gs, gs, 3), dtype=np.float64)
        rgb[grid == 1] = [0.22, 0.22, 0.22]
        rgb[grid == 2] = [0.72, 0.38, 0.12]

        extent = [0, gs * cs, gs * cs, 0]
        ax.imshow(rgb, origin="upper", extent=extent, interpolation="nearest")

        for i in range(gs + 1):
            ax.axhline(y=i * cs, color="gray", linewidth=0.08, alpha=0.2)
            ax.axvline(x=i * cs, color="gray", linewidth=0.08, alpha=0.2)

        if len(traj) > 1:
            for i in range(len(traj) - 1):
                p_idx = planners[i] if i < len(planners) else 3
                color = PLANNER_COLORS.get(p_idx, "gray")
                x0, y0 = traj[i]
                x1, y1 = traj[i + 1]
                ax.plot([x0, x1], [y0, y1], color=color,
                        linewidth=1.5, alpha=0.8, zorder=7)

            step_interval = max(1, len(traj) // 12)
            for i in range(0, len(traj), step_interval):
                p_idx = planners[i] if i < len(planners) else 3
                color = PLANNER_COLORS.get(p_idx, "gray")
                ghost = plt.Circle(
                    traj[i], rr, fill=True, facecolor=color,
                    alpha=0.07, edgecolor="none", zorder=5,
                )
                ax.add_patch(ghost)

        if traj:
            ax.plot(traj[0][0], traj[0][1], "o", color="cyan",
                    markersize=10, markeredgecolor="darkblue",
                    markeredgewidth=1.0, zorder=12)
            sc = plt.Circle(
                traj[0], rr, fill=False, edgecolor="darkblue",
                linewidth=1.2, zorder=11,
            )
            ax.add_patch(sc)

        if traj:
            end_ok = episode_data["goal_reached"]
            end_col = "limegreen" if end_ok else (
                "red" if episode_data["collision"] else "gray"
            )
            ax.plot(traj[-1][0], traj[-1][1],
                    "D" if end_ok else "s",
                    color=end_col, markersize=9,
                    markeredgecolor="black", markeredgewidth=0.8,
                    zorder=12)
            ec = plt.Circle(
                traj[-1], rr, fill=False, edgecolor=end_col,
                linewidth=1.2, linestyle="--", zorder=11,
            )
            ax.add_patch(ec)

        gx, gy = episode_data["goal_pos"]
        ax.plot(gx, gy, marker="*", color="limegreen", markersize=18,
                markeredgecolor="darkgreen", markeredgewidth=0.8, zorder=12)
        gc = plt.Circle(
            (gx, gy), episode_data["goal_radius"],
            fill=False, edgecolor="green",
            linestyle="--", linewidth=1.2, alpha=0.7, zorder=9,
        )
        ax.add_patch(gc)

        for obj in episode_data.get("dynamic_objects", []):
            ax.plot(obj["x"], obj["y"], "o", color="red", markersize=5,
                    markeredgecolor="darkred", markeredgewidth=0.5, zorder=10)

        status = "✓ GOAL" if episode_data["goal_reached"] else (
            "✗ COLLISION" if episode_data["collision"] else "— TIMEOUT"
        )
        tc = "green" if episode_data["goal_reached"] else (
            "red" if episode_data["collision"] else "gray"
        )
        path_len = _path_length(traj)
        title = (
            f"{status}   Steps: {episode_data['steps']}   "
            f"Path: {path_len:.1f}m   R: {episode_data['total_reward']:.1f}"
        )
        if title_extra:
            title += f"\n{title_extra}"
        ax.set_title(title, fontsize=9, pad=6, color=tc)
        ax.set_xlabel("X (m)", fontsize=7)
        ax.set_ylabel("Y (m)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect("equal")
        ax.set_xlim(0, gs * cs)
        ax.set_ylim(gs * cs, 0)

    def plot_success_detail(
        self,
        episode_data: Dict,
        episode: int,
    ) -> Optional[str]:
        if not HAS_MATPLOTLIB:
            return None

        fig = plt.figure(figsize=(20, 10))
        gs_layout = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.35)

        traj = episode_data["trajectory"]
        planners = episode_data["planners_used"]
        velocities = episode_data["velocities"]
        d_goal = episode_data["d_goal_list"]
        errors = episode_data["model_errors"]

        ax_map = fig.add_subplot(gs_layout[:2, :2])

        start = traj[0] if traj else (0, 0)
        goal = episode_data["goal_pos"]
        straight = _straight_distance(start, goal)
        path_len = _path_length(traj)
        efficiency = (straight / path_len * 100) if path_len > 0 else 0

        self._draw_map_with_trajectory(
            ax_map, episode_data,
            title_extra=f"Ep {episode}   Straight: {straight:.1f}m   "
                        f"Efficiency: {efficiency:.0f}%",
        )

        used_planners = set(planners)
        legend_patches = [
            mpatches.Patch(color=PLANNER_COLORS[i], label=PLANNER_NAMES[i])
            for i in sorted(used_planners) if i in PLANNER_COLORS
        ]
        if legend_patches:
            ax_map.legend(
                handles=legend_patches, loc="upper right",
                fontsize=7, framealpha=0.8,
            )

        ax_dist = fig.add_subplot(gs_layout[0, 2])
        if d_goal:
            steps_x = list(range(len(d_goal)))
            ax_dist.plot(steps_x, d_goal, color="navy", linewidth=1.2)
            ax_dist.axhline(
                y=episode_data["goal_radius"], color="green",
                linestyle="--", linewidth=1.0, alpha=0.7,
                label=f"Goal r={episode_data['goal_radius']:.2f}m",
            )
            ax_dist.fill_between(steps_x, 0, d_goal, alpha=0.08, color="navy")
            ax_dist.legend(fontsize=7)
        ax_dist.set_title("Distance to Goal", fontsize=9)
        ax_dist.set_xlabel("Step", fontsize=8)
        ax_dist.set_ylabel("Distance (m)", fontsize=8)
        ax_dist.grid(True, alpha=0.3)
        ax_dist.tick_params(labelsize=7)

        ax_vel = fig.add_subplot(gs_layout[1, 2])
        if velocities:
            v_lin = [v[0] for v in velocities]
            v_ang = [v[1] for v in velocities]
            steps_v = list(range(len(velocities)))
            ax_vel.plot(steps_v, v_lin, color="blue", linewidth=1.0,
                        alpha=0.8, label="v (m/s)")
            ax_vel.plot(steps_v, v_ang, color="red", linewidth=0.8,
                        alpha=0.6, label="ω (rad/s)")
            ax_vel.axhline(y=0, color="gray", linewidth=0.5)
            ax_vel.legend(fontsize=7)
        ax_vel.set_title("Velocities", fontsize=9)
        ax_vel.set_xlabel("Step", fontsize=8)
        ax_vel.grid(True, alpha=0.3)
        ax_vel.tick_params(labelsize=7)

        ax_err = fig.add_subplot(gs_layout[2, 0])
        if errors and any(e > 0 for e in errors):
            ax_err.plot(errors, color="orange", linewidth=1.0, alpha=0.7)
            if len(errors) > 10:
                w = min(20, len(errors))
                smoothed = np.convolve(errors, np.ones(w) / w, mode="valid")
                ax_err.plot(
                    range(w - 1, len(errors)), smoothed,
                    color="darkorange", linewidth=1.5,
                )
        ax_err.set_title("Model Prediction Error", fontsize=9)
        ax_err.set_xlabel("Step", fontsize=8)
        ax_err.set_ylabel("Error", fontsize=8)
        ax_err.grid(True, alpha=0.3)
        ax_err.tick_params(labelsize=7)

        ax_plan = fig.add_subplot(gs_layout[2, 1:])
        if planners:
            for i in range(len(planners)):
                p_idx = planners[i]
                color = PLANNER_COLORS.get(p_idx, "gray")
                ax_plan.barh(0, 1, left=i, height=0.6,
                             color=color, alpha=0.8)

            ax_plan.set_xlim(0, len(planners))
            ax_plan.set_ylim(-0.5, 0.5)
            ax_plan.set_yticks([])

            prev_p = planners[0] if planners else -1
            switches = 0
            for i, p in enumerate(planners):
                if p != prev_p:
                    ax_plan.axvline(x=i, color="black", linewidth=0.8, alpha=0.5)
                    switches += 1
                    prev_p = p

            used = set(planners)
            patches = [
                mpatches.Patch(color=PLANNER_COLORS[i], label=PLANNER_NAMES[i])
                for i in sorted(used) if i in PLANNER_COLORS
            ]
            ax_plan.legend(handles=patches, loc="upper right", fontsize=7,
                           ncol=len(patches))
            ax_plan.set_title(
                f"Planner Selection Timeline ({switches} switches)",
                fontsize=9,
            )
            ax_plan.set_xlabel("Step", fontsize=8)
            ax_plan.tick_params(labelsize=7)

        fig.suptitle(
            f"SUCCESS — Episode {episode}   "
            f"Steps: {episode_data['steps']}   "
            f"Path: {path_len:.1f}m   "
            f"Reward: {episode_data['total_reward']:.1f}   "
            f"Efficiency: {efficiency:.0f}%",
            fontsize=11, fontweight="bold", color="green",
        )

        fname = f"success_ep{episode:05d}.png"
        path = self.plot_dir / "successes" / fname
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return str(path)

    def plot_training_curves(self, logger: Logger, episode: int):
        """Графики: награды, длины, success rate, потери модели, ошибки, планировщики."""
        if not HAS_MATPLOTLIB:
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        ax = axes[0, 0]
        rewards = logger.episode_rewards
        if rewards:
            ax.plot(rewards, alpha=0.3, color="blue")
            if len(rewards) >= 10:
                w = min(50, len(rewards))
                sm = np.convolve(rewards, np.ones(w) / w, mode="valid")
                ax.plot(range(w - 1, len(rewards)), sm,
                        color="blue", linewidth=2)
        ax.set_title("Episode Reward")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Reward")
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        lengths = logger.episode_lengths
        if lengths:
            ax.plot(lengths, alpha=0.3, color="green")
            if len(lengths) >= 10:
                w = min(50, len(lengths))
                sm = np.convolve(lengths, np.ones(w) / w, mode="valid")
                ax.plot(range(w - 1, len(lengths)), sm,
                        color="green", linewidth=2)
        ax.set_title("Episode Length")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")
        ax.grid(True, alpha=0.3)

        ax = axes[0, 2]
        succ = [int(s) for s in logger.episode_successes]
        if succ:
            w = min(50, len(succ))
            rates = [np.mean(succ[max(0, i - w):i + 1]) for i in range(len(succ))]
            ax.plot(rates, color="red", linewidth=2)
        ax.set_title("Success Rate")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Rate")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        if logger.model_losses:
            total = [m.get("total_loss", 0) for m in logger.model_losses]
            ax.plot(total, alpha=0.4, color="purple")
            if len(total) >= 10:
                w = min(50, len(total))
                sm = np.convolve(total, np.ones(w) / w, mode="valid")
                ax.plot(range(w - 1, len(total)), sm,
                        color="purple", linewidth=2)
        ax.set_title("World Model Loss")
        ax.set_xlabel("Update")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        if logger.model_errors:
            ax.plot(logger.model_errors, alpha=0.3, color="orange")
            if len(logger.model_errors) >= 10:
                w = min(100, len(logger.model_errors))
                sm = np.convolve(logger.model_errors,
                                 np.ones(w) / w, mode="valid")
                ax.plot(range(w - 1, len(logger.model_errors)),
                        sm, color="orange", linewidth=2)
        ax.set_title("Model Prediction Error")
        ax.set_xlabel("Step")
        ax.set_ylabel("Error")
        ax.grid(True, alpha=0.3)

        ax = axes[1, 2]
        if logger.planner_stats:
            usage = defaultdict(list)
            for stats in logger.planner_stats:
                u = stats.get("planner_usage", {})
                for i in range(5):
                    usage[i].append(u.get(i, 0))

            bottom = np.zeros(len(logger.planner_stats))
            for i in range(5):
                vals = np.array(usage[i], dtype=float)
                ax.bar(range(len(vals)), vals, bottom=bottom,
                       color=PLANNER_COLORS[i], label=PLANNER_NAMES[i],
                       alpha=0.7, width=1.0)
                bottom += vals
            ax.legend(fontsize=7)
        ax.set_title("Planner Usage per Episode")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Steps")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = self.plot_dir / f"training_curves_ep{episode:05d}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    def plot_planner_distribution(
        self,
        planner_selections: List[List[int]],
        episode: int,
    ):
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

        names = [PLANNER_NAMES[i] for i in range(5)]
        values = [counts.get(i, 0) / total * 100 for i in range(5)]
        colors = [PLANNER_COLORS[i] for i in range(5)]
        bars = ax.bar(names, values, color=colors, alpha=0.8)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", fontsize=10)

        ax.set_title(f"Planner Distribution (last 100 eps, ep {episode})")
        ax.set_ylabel("Usage (%)")
        ax.set_ylim(0, max(values) * 1.2 + 5)
        ax.grid(True, alpha=0.3, axis="y")

        path = self.plot_dir / f"planner_dist_ep{episode:05d}.png"
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)


def _path_length(traj: List[Tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(traj)):
        dx = traj[i][0] - traj[i - 1][0]
        dy = traj[i][1] - traj[i - 1][1]
        total += math.sqrt(dx * dx + dy * dy)
    return total


def _straight_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class SuccessLogger:
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.txt_path = self.log_dir / "successes.txt"
        self.json_path = self.log_dir / "successes.json"
        self.json_data: List[Dict] = []

        with open(self.txt_path, "w", encoding="utf-8") as f:
            f.write(f"{'=' * 80}\n")
            f.write(f"  SUCCESSFUL EPISODES LOG\n")
            f.write(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'=' * 80}\n\n")

    def log_success(self, episode: int, episode_data: Dict):
        traj = episode_data["trajectory"]
        planners = episode_data["planners_used"]
        velocities = episode_data["velocities"]

        path_len = _path_length(traj)
        start = traj[0] if traj else (0, 0)
        goal = episode_data["goal_pos"]
        straight = _straight_distance(start, goal)
        efficiency = (straight / path_len * 100) if path_len > 0 else 0

        switches = 0
        planner_sequence = []
        if planners:
            prev = planners[0]
            planner_sequence.append(PLANNER_NAMES.get(prev, f"#{prev}"))
            for p in planners[1:]:
                if p != prev:
                    switches += 1
                    planner_sequence.append(PLANNER_NAMES.get(p, f"#{p}"))
                    prev = p

        usage = defaultdict(int)
        for p in planners:
            usage[p] += 1
        usage_str = ", ".join(
            f"{PLANNER_NAMES.get(k, f'#{k}')}: {v}"
            for k, v in sorted(usage.items())
        )

        avg_v = np.mean([abs(v[0]) for v in velocities]) if velocities else 0
        max_v = max(abs(v[0]) for v in velocities) if velocities else 0
        avg_omega = np.mean([abs(v[1]) for v in velocities]) if velocities else 0

        with open(self.txt_path, "a", encoding="utf-8") as f:
            f.write(f"── Episode {episode} ──\n")
            f.write(f"  Steps:           {episode_data['steps']}\n")
            f.write(f"  Path length:     {path_len:.2f} m\n")
            f.write(f"  Straight dist:   {straight:.2f} m\n")
            f.write(f"  Efficiency:      {efficiency:.1f}%\n")
            f.write(f"  Total reward:    {episode_data['total_reward']:.2f}\n")
            f.write(f"  Avg |v|:         {avg_v:.3f} m/s\n")
            f.write(f"  Max |v|:         {max_v:.3f} m/s\n")
            f.write(f"  Avg |ω|:         {avg_omega:.3f} rad/s\n")
            f.write(f"  Planner usage:   {usage_str}\n")
            f.write(f"  Switches:        {switches}\n")
            f.write(f"  Planner order:   {' → '.join(planner_sequence)}\n")
            f.write(f"  Start:           ({start[0]:.2f}, {start[1]:.2f})\n")
            f.write(f"  Goal:            ({goal[0]:.2f}, {goal[1]:.2f})\n")
            f.write(f"\n")

        entry = {
            "episode": episode,
            "steps": episode_data["steps"],
            "path_length": round(path_len, 3),
            "straight_distance": round(straight, 3),
            "efficiency_pct": round(efficiency, 1),
            "total_reward": round(episode_data["total_reward"], 2),
            "planner_usage": {
                PLANNER_NAMES.get(k, str(k)): v
                for k, v in sorted(usage.items())
            },
            "planner_switches": switches,
            "planner_order": planner_sequence,
            "avg_v": round(avg_v, 4),
            "max_v": round(max_v, 4),
            "avg_omega": round(avg_omega, 4),
            "start": [round(v, 3) for v in start],
            "goal": [round(v, 3) for v in goal],
        }
        self.json_data.append(entry)

        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.json_data, f, indent=2, ensure_ascii=False)
