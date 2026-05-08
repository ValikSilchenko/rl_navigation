"""
Скрипт для визуальной проверки генерации лабиринтов.

Показывает:
  • Стены, статические препятствия, свободные ячейки
  • Робот (синий круг в реальном масштабе) + направление
  • Цель + радиус достижения
  • Динамические объекты + вектор скорости
  • Контур робота в нескольких точках для оценки проходимости

Запуск:
    python test_maze_render.py                           # 4 карты
    python test_maze_render.py --num 9 --seed 100        # 9 карт
    python test_maze_render.py --save maps.png           # сохранить
    python test_maze_render.py --grid-size 60 --robot-radius 0.4
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    print("[ERROR] matplotlib is required: pip install matplotlib")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config, Config
from environment import NavigationEnv


def _draw_robot_ghost(ax, x, y, radius, color="dodgerblue", alpha=0.15):
    """Рисует полупрозрачный контур робота (для оценки проходимости)."""
    c = plt.Circle((x, y), radius, fill=True, facecolor=color,
                    edgecolor="none", alpha=alpha, zorder=6)
    ax.add_patch(c)


def render_single_map(
    ax: plt.Axes,
    env: NavigationEnv,
    map_index: int,
    seed: int,
    show_ghosts: bool = True,
):
    """
    Сбрасывает среду, рисует карту на осях matplotlib.
    """
    state, info = env.reset(seed=seed)
    grid = env.get_static_map()
    cs = env.cell_size
    gs = env.grid_size
    rr = env.robot_radius

    # ---- RGB-карта ----
    rgb = np.ones((gs, gs, 3), dtype=np.float64)
    rgb[grid == 1] = [0.22, 0.22, 0.22]      # стены
    rgb[grid == 2] = [0.72, 0.38, 0.12]      # препятствия

    extent = [0, gs * cs, gs * cs, 0]
    ax.imshow(rgb, origin="upper", extent=extent, interpolation="nearest")

    # ---- Тонкая сетка ----
    for i in range(gs + 1):
        ax.axhline(y=i * cs, color="gray", linewidth=0.12, alpha=0.35)
        ax.axvline(x=i * cs, color="gray", linewidth=0.12, alpha=0.35)

    # ---- Робот ----
    rx, ry, rtheta = env.robot_x, env.robot_y, env.robot_theta
    robot_patch = plt.Circle(
        (rx, ry), rr, color="dodgerblue", alpha=0.85, zorder=10,
    )
    ax.add_patch(robot_patch)

    # Стрелка направления
    arr_len = rr * 2.2
    ax.annotate(
        "", xy=(rx + arr_len * math.cos(rtheta),
                ry + arr_len * math.sin(rtheta)),
        xytext=(rx, ry),
        arrowprops=dict(arrowstyle="->", color="navy", lw=1.8),
        zorder=11,
    )

    # ---- «Призраки» робота вдоль проходов для оценки масштаба ----
    if show_ghosts:
        free_cells = list(zip(*np.where(grid == 0)))
        if len(free_cells) > 20:
            step = max(1, len(free_cells) // 15)
            for i in range(0, len(free_cells), step):
                gr, gc = free_cells[i]
                gx = (gc + 0.5) * cs
                gy = (gr + 0.5) * cs
                _draw_robot_ghost(ax, gx, gy, rr)

    # ---- Цель ----
    gx, gy = env.goal_x, env.goal_y
    ax.plot(gx, gy, marker="*", color="limegreen", markersize=16,
            markeredgecolor="darkgreen", markeredgewidth=0.8, zorder=10)
    goal_circle = plt.Circle(
        (gx, gy), env.goal_radius, fill=False,
        edgecolor="green", linestyle="--", linewidth=1.0, alpha=0.6, zorder=9,
    )
    ax.add_patch(goal_circle)

    # ---- Динамические объекты ----
    for obj in env.dynamic_objects:
        ox, oy = obj["x"], obj["y"]
        ax.plot(ox, oy, "o", color="red", markersize=7,
                markeredgecolor="darkred", markeredgewidth=0.6, zorder=10)
        speed = math.sqrt(obj["vx"] ** 2 + obj["vy"] ** 2)
        if speed > 1e-3:
            ax.annotate(
                "", xy=(ox + obj["vx"] * 1.5, oy + obj["vy"] * 1.5),
                xytext=(ox, oy),
                arrowprops=dict(arrowstyle="->", color="red", lw=1.2, alpha=0.7),
                zorder=11,
            )

    # ---- Статистика ----
    n_walls = int(np.sum(grid == 1))
    n_obs = int(np.sum(grid == 2))
    n_free = int(np.sum(grid == 0))
    d_goal = info["d_goal"]

    robot_diam_cells = 2 * rr / cs

    title = (
        f"Map #{map_index + 1}  seed={seed}\n"
        f"Free:{n_free}  Walls:{n_walls}  Obs:{n_obs}  "
        f"d_goal:{d_goal:.1f}m  "
        f"robot⌀≈{robot_diam_cells:.1f} cells"
    )
    ax.set_title(title, fontsize=8, pad=6)
    ax.set_xlabel("X (m)", fontsize=7)
    ax.set_ylabel("Y (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal")
    ax.set_xlim(0, gs * cs)
    ax.set_ylim(gs * cs, 0)


def render_maps(
    num_maps: int = 4,
    base_seed: int = 42,
    config_path: str = "config.yaml",
    save_path: str = "",
    grid_size_override: int = 0,
    obstacles_override: int = -1,
    robot_radius_override: float = 0.0,
    show_ghosts: bool = True,
):
    """Генерирует и показывает/сохраняет набор карт."""
    config = load_config(config_path)

    if grid_size_override > 0:
        config.environment.grid_size = grid_size_override
    if obstacles_override >= 0:
        config.maze.num_static_obstacles = obstacles_override
    if robot_radius_override > 0:
        config.robot.radius = robot_radius_override

    # Раскладка subplot-ов
    if num_maps == 1:
        rows, cols = 1, 1
    elif num_maps <= 2:
        rows, cols = 1, 2
    elif num_maps <= 4:
        rows, cols = 2, 2
    elif num_maps <= 6:
        rows, cols = 2, 3
    elif num_maps <= 9:
        rows, cols = 3, 3
    elif num_maps <= 12:
        rows, cols = 3, 4
    else:
        cols = 5
        rows = math.ceil(num_maps / cols)

    fig_w = cols * 5.8
    fig_h = rows * 5.8
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h))

    if num_maps == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes[np.newaxis, :]
    elif cols == 1:
        axes = axes[:, np.newaxis]

    env = NavigationEnv(config)

    print(f"{'=' * 60}")
    print(f"  MAZE GENERATION TEST")
    print(f"{'=' * 60}")
    print(f"  Maps to generate:   {num_maps}")
    print(f"  Grid size:          {config.environment.grid_size}×{config.environment.grid_size}")
    print(f"  Cell size:          {config.environment.cell_size} m")
    print(f"  Robot radius:       {config.robot.radius} m")
    print(f"  Robot diameter:     {2 * config.robot.radius:.2f} m "
          f"(≈ {2 * config.robot.radius / config.environment.cell_size:.1f} cells)")
    print(f"  Static obstacles:   {config.maze.num_static_obstacles}")
    print(f"  Dynamic objects:    {config.environment.n_dynamic_objects}")
    print(f"  Base seed:          {base_seed}")
    print(f"  Ghost overlay:      {show_ghosts}")
    print(f"{'=' * 60}\n")

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r, c]
            if idx < num_maps:
                seed = base_seed + idx
                render_single_map(ax, env, idx, seed, show_ghosts)

                info = env._get_info()
                grid = env.get_static_map()
                print(
                    f"  Map #{idx + 1:2d}  seed={seed:5d}  "
                    f"robot=({env.robot_x:5.1f},{env.robot_y:5.1f})  "
                    f"goal=({env.goal_x:5.1f},{env.goal_y:5.1f})  "
                    f"d={info['d_goal']:5.1f}m  "
                    f"free={int(np.sum(grid == 0)):4d}  "
                    f"walls={int(np.sum(grid == 1)):4d}  "
                    f"obs={int(np.sum(grid == 2)):3d}"
                )
                idx += 1
            else:
                ax.axis("off")

    # Общая легенда
    legend_elements = [
        mpatches.Patch(facecolor="white", edgecolor="gray", label="Free space"),
        mpatches.Patch(facecolor=[0.22, 0.22, 0.22], label="Walls"),
        mpatches.Patch(facecolor=[0.72, 0.38, 0.12], label="Static obstacle"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="dodgerblue",
                    markersize=10, label="Robot (actual size)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="limegreen",
                    markersize=12, label="Goal"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="red",
                    markersize=8, label="Dynamic object"),
        mpatches.Patch(facecolor="dodgerblue", alpha=0.2,
                       label="Robot ghost (passage check)"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=4,
        fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.01),
    )

    fig.suptitle(
        f"Maze Generation Test — {num_maps} maps   "
        f"grid={config.environment.grid_size}×{config.environment.grid_size}   "
        f"cell={config.environment.cell_size}m   "
        f"robot⌀={2 * config.robot.radius:.2f}m",
        fontsize=12, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.07)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\n[SAVED] {save_path}")
    else:
        print("\n[INFO] Showing maps — close window to exit")
        plt.show()

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Visual test for maze generation with robot-aware passages"
    )
    parser.add_argument("--num", type=int, default=4,
                        help="Number of maps (default: 4)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed (default: 42)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Config file (default: config.yaml)")
    parser.add_argument("--save", type=str, default="",
                        help="Save to file (e.g. --save maps.png)")
    parser.add_argument("--grid-size", type=int, default=0,
                        help="Override grid size (0 = config)")
    parser.add_argument("--obstacles", type=int, default=-1,
                        help="Override obstacle count (-1 = config)")
    parser.add_argument("--robot-radius", type=float, default=0.0,
                        help="Override robot radius in meters (0 = config)")
    parser.add_argument("--no-ghosts", action="store_true",
                        help="Disable robot ghost overlay")

    args = parser.parse_args()
    if args.num < 1:
        print("[ERROR] --num must be ≥ 1")
        sys.exit(1)

    render_maps(
        num_maps=args.num,
        base_seed=args.seed,
        config_path=args.config,
        save_path=args.save,
        grid_size_override=args.grid_size,
        obstacles_override=args.obstacles,
        robot_radius_override=args.robot_radius,
        show_ghosts=not args.no_ghosts,
    )


if __name__ == "__main__":
    main()
