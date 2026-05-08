"""
Тестовый скрипт для визуальной проверки каждого планировщика.

Создаёт среду, генерирует лабиринт, запускает выбранный планировщик
на N шагов и рисует:
  - карту лабиринта
  - траекторию робота
  - позицию робота (синий) и цели (зелёная)
  - контур робота (реальный масштаб)

Запуск:
    python test_planners.py                          # все 5 планировщиков
    python test_planners.py --planner astar          # только A*
    python test_planners.py --planner dwa --steps 200
    python test_planners.py --planner all --seed 77 --save
    python test_planners.py --list                   # список доступных планировщиков
"""

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
except ImportError:
    print("[ERROR] matplotlib is required: pip install matplotlib")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))

from config import load_config, Config
from environment import NavigationEnv
from planners import (
    AStarPlanner,
    DStarLitePlanner,
    RRTStarPlanner,
    DWAPlanner,
    TEBPlanner,
)


# ---------------------------------------------------------------------------
#  Реестр планировщиков
# ---------------------------------------------------------------------------

PLANNER_REGISTRY = {
    "astar":     {"class": AStarPlanner,     "name": "A*",       "color": "blue"},
    "dstar":     {"class": DStarLitePlanner, "name": "D* Lite",  "color": "green"},
    "rrt_star":  {"class": RRTStarPlanner,   "name": "RRT*",     "color": "orange"},
    "dwa":       {"class": DWAPlanner,       "name": "DWA",      "color": "red"},
    "teb":       {"class": TEBPlanner,       "name": "TEB",      "color": "purple"},
}


# ---------------------------------------------------------------------------
#  Симуляция одного планировщика
# ---------------------------------------------------------------------------

def run_planner(
    env: NavigationEnv,
    planner_key: str,
    max_steps: int,
    seed: int,
) -> Dict:
    """
    Сбрасывает среду, инициализирует планировщик и выполняет до max_steps шагов.

    Returns:
        dict с результатами:
            trajectory — список (x, y)
            theta_list — список углов
            goal_reached — bool
            collision — bool
            steps — int
            time_s — float (время вычислений)
            planner_name — str
    """
    state, info = env.reset(seed=seed)

    entry = PLANNER_REGISTRY[planner_key]
    planner_cls = entry["class"]
    planner_name = entry["name"]

    planner = planner_cls(
        static_map=env.get_static_map(),
        goal=env.get_goal(),
        robot_limits=env.get_robot_limits(),
    )

    trajectory = [(env.robot_x, env.robot_y)]
    theta_list = [env.robot_theta]

    goal_reached = False
    collision = False
    t_start = time.time()

    for step in range(max_steps):
        robot_state = env.get_robot_state_raw()
        result = planner.plan(robot_state)

        if result is None:
            v, omega = 0.0, 0.0
        else:
            v, omega = result

        env.set_velocity(v, omega)
        # Действие = 0 (не важно для теста, нужно для step())
        next_state, reward, terminated, truncated, info = env.step(0)

        trajectory.append((env.robot_x, env.robot_y))
        theta_list.append(env.robot_theta)

        if info.get("goal_reached", False):
            goal_reached = True
            break
        if info.get("collision", False):
            collision = True
            break
        if truncated:
            break

    elapsed = time.time() - t_start

    return {
        "trajectory": trajectory,
        "theta_list": theta_list,
        "goal_reached": goal_reached,
        "collision": collision,
        "steps": len(trajectory) - 1,
        "time_s": elapsed,
        "planner_name": planner_name,
        "planner_key": planner_key,
    }


# ---------------------------------------------------------------------------
#  Визуализация
# ---------------------------------------------------------------------------

def plot_result(
    ax: plt.Axes,
    env: NavigationEnv,
    result: Dict,
):
    """Рисует результат работы планировщика на осях matplotlib."""
    grid = env.get_static_map()
    cs = env.cell_size
    gs = env.grid_size
    rr = env.robot_radius
    color = PLANNER_REGISTRY[result["planner_key"]]["color"]

    # ---- Карта ----
    rgb = np.ones((gs, gs, 3), dtype=np.float64)
    rgb[grid == 1] = [0.22, 0.22, 0.22]
    rgb[grid == 2] = [0.72, 0.38, 0.12]

    extent = [0, gs * cs, gs * cs, 0]
    ax.imshow(rgb, origin="upper", extent=extent, interpolation="nearest")

    # Сетка
    for i in range(gs + 1):
        ax.axhline(y=i * cs, color="gray", linewidth=0.1, alpha=0.3)
        ax.axvline(x=i * cs, color="gray", linewidth=0.1, alpha=0.3)

    # ---- Траектория ----
    traj = result["trajectory"]
    if len(traj) > 1:
        xs = [p[0] for p in traj]
        ys = [p[1] for p in traj]
        ax.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85, zorder=7)

        # Контуры робота вдоль пути (каждые N шагов)
        step_interval = max(1, len(traj) // 12)
        for i in range(0, len(traj), step_interval):
            ghost = plt.Circle(
                traj[i], rr, fill=True, facecolor=color,
                alpha=0.10, edgecolor="none", zorder=5,
            )
            ax.add_patch(ghost)

    # ---- Стартовая позиция ----
    if traj:
        ax.plot(traj[0][0], traj[0][1], "o", color="cyan",
                markersize=10, markeredgecolor="darkblue",
                markeredgewidth=1.0, zorder=12, label="Start")
        start_circle = plt.Circle(
            traj[0], rr, fill=False, edgecolor="darkblue",
            linewidth=1.2, linestyle="-", zorder=11,
        )
        ax.add_patch(start_circle)

    # ---- Конечная позиция ----
    if traj:
        end_marker = "s" if not result["goal_reached"] else "D"
        end_color = "red" if result["collision"] else color
        ax.plot(traj[-1][0], traj[-1][1], end_marker, color=end_color,
                markersize=8, markeredgecolor="black",
                markeredgewidth=0.8, zorder=12, label="End")
        end_circle = plt.Circle(
            traj[-1], rr, fill=False, edgecolor=end_color,
            linewidth=1.2, linestyle="--", zorder=11,
        )
        ax.add_patch(end_circle)

    # ---- Цель ----
    gx, gy = env.goal_x, env.goal_y
    ax.plot(gx, gy, marker="*", color="limegreen", markersize=18,
            markeredgecolor="darkgreen", markeredgewidth=0.8, zorder=12)
    goal_circle = plt.Circle(
        (gx, gy), env.goal_radius, fill=False, edgecolor="green",
        linestyle="--", linewidth=1.2, alpha=0.7, zorder=9,
    )
    ax.add_patch(goal_circle)

    # ---- Динамические объекты (начальные позиции) ----
    for obj in env.dynamic_objects:
        ax.plot(obj["x"], obj["y"], "o", color="red", markersize=5,
                markeredgecolor="darkred", markeredgewidth=0.5, zorder=10)

    # ---- Заголовок ----
    status = "✓ GOAL" if result["goal_reached"] else (
        "✗ COLLISION" if result["collision"] else "— TIMEOUT"
    )
    title = (
        f"{result['planner_name']}   {status}\n"
        f"Steps: {result['steps']}   "
        f"Time: {result['time_s']:.2f}s   "
        f"Path len: {_path_length(traj):.1f}m"
    )
    title_color = (
        "green" if result["goal_reached"]
        else ("red" if result["collision"] else "gray")
    )
    ax.set_title(title, fontsize=9, pad=6, color=title_color)
    ax.set_xlabel("X (m)", fontsize=7)
    ax.set_ylabel("Y (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal")
    ax.set_xlim(0, gs * cs)
    ax.set_ylim(gs * cs, 0)


def _path_length(traj: List[Tuple[float, float]]) -> float:
    """Суммарная длина ломаной."""
    total = 0.0
    for i in range(1, len(traj)):
        dx = traj[i][0] - traj[i - 1][0]
        dy = traj[i][1] - traj[i - 1][1]
        total += math.sqrt(dx * dx + dy * dy)
    return total


# ---------------------------------------------------------------------------
#  Главная функция
# ---------------------------------------------------------------------------

def test_planners(
    planner_keys: List[str],
    seed: int = 42,
    max_steps: int = 300,
    config_path: str = "config.yaml",
    save_path: str = "",
    grid_size_override: int = 0,
    robot_radius_override: float = 0.0,
):
    """
    Запускает каждый планировщик из списка на одной и той же карте
    и выводит результаты.
    """
    config = load_config(config_path)

    if grid_size_override > 0:
        config.environment.grid_size = grid_size_override
    if robot_radius_override > 0:
        config.robot.radius = robot_radius_override

    # Увеличиваем лимит шагов
    config.environment.max_steps = max(config.environment.max_steps, max_steps + 50)

    n = len(planner_keys)

    if n <= 2:
        rows, cols = 1, n
    elif n <= 4:
        rows, cols = 2, 2
    elif n <= 6:
        rows, cols = 2, 3
    else:
        cols = 3
        rows = math.ceil(n / cols)

    fig_w = cols * 6.5
    fig_h = rows * 6.5
    fig, axes = plt.subplots(rows, cols, figsize=(fig_w, fig_h), squeeze=False)

    env = NavigationEnv(config)

    print(f"{'=' * 65}")
    print(f"  PLANNER TEST")
    print(f"{'=' * 65}")
    print(f"  Grid:        {config.environment.grid_size}×{config.environment.grid_size}")
    print(f"  Cell size:   {config.environment.cell_size} m")
    print(f"  Robot radius:{config.robot.radius} m")
    print(f"  Max steps:   {max_steps}")
    print(f"  Seed:        {seed}")
    print(f"  Planners:    {', '.join(planner_keys)}")
    print(f"{'=' * 65}\n")

    results = []

    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axes[r][c]
            if idx < n:
                key = planner_keys[idx]
                print(f"  Running {PLANNER_REGISTRY[key]['name']}...", end="", flush=True)

                result = run_planner(env, key, max_steps, seed)
                results.append(result)

                status = ("GOAL ✓" if result["goal_reached"]
                          else ("COLLISION ✗" if result["collision"] else "TIMEOUT"))
                print(
                    f"  {status}  "
                    f"steps={result['steps']:4d}  "
                    f"path={_path_length(result['trajectory']):6.1f}m  "
                    f"time={result['time_s']:.2f}s"
                )

                plot_result(ax, env, result)
                idx += 1
            else:
                ax.axis("off")

    # Общая легенда
    legend_elements = [
        mpatches.Patch(facecolor="white", edgecolor="gray", label="Free"),
        mpatches.Patch(facecolor=[0.22, 0.22, 0.22], label="Wall"),
        mpatches.Patch(facecolor=[0.72, 0.38, 0.12], label="Obstacle"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="cyan",
                    markersize=9, label="Start"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="limegreen",
                    markersize=12, label="Goal"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="red",
                    markersize=7, label="Dyn. object"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=6,
        fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.01),
    )

    fig.suptitle(
        f"Planner Comparison — seed={seed}, "
        f"grid={config.environment.grid_size}×{config.environment.grid_size}, "
        f"robot⌀={2 * config.robot.radius:.2f}m",
        fontsize=12, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\n[SAVED] {save_path}")
    else:
        # Сохраняем по умолчанию рядом со скриптом
        default_name = "planner_test.png"
        fig.savefig(default_name, dpi=150, bbox_inches="tight")
        print(f"\n[SAVED] {default_name}")
        try:
            plt.show()
        except Exception:
            pass

    plt.close(fig)

    # Сводная таблица
    print(f"\n{'=' * 65}")
    print(f"  {'Planner':<12} {'Status':<12} {'Steps':>6} {'Path(m)':>8} {'Time(s)':>8}")
    print(f"  {'-' * 52}")
    for res in results:
        status = ("GOAL" if res["goal_reached"]
                  else ("COLL" if res["collision"] else "TOUT"))
        print(
            f"  {res['planner_name']:<12} {status:<12} "
            f"{res['steps']:>6} "
            f"{_path_length(res['trajectory']):>8.1f} "
            f"{res['time_s']:>8.2f}"
        )
    print(f"{'=' * 65}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Test individual planners on a generated maze"
    )
    parser.add_argument(
        "--planner", type=str, default="all",
        help="Planner to test: astar, dstar, rrt_star, dwa, teb, all (default: all)"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_steps", type=int, default=300,
                        help="Max simulation steps per planner")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--save", type=str, default="",
                        help="Save figure to file")
    parser.add_argument("--grid-size", type=int, default=0)
    parser.add_argument("--robot-radius", type=float, default=0.0)
    parser.add_argument("--list", action="store_true",
                        help="List available planners and exit")

    args = parser.parse_args()

    if args.list:
        print("Available planners:")
        for key, entry in PLANNER_REGISTRY.items():
            print(f"  {key:<12} — {entry['name']}")
        sys.exit(0)

    if args.planner == "all":
        keys = list(PLANNER_REGISTRY.keys())
    else:
        keys_input = [k.strip() for k in args.planner.split(",")]
        keys = []
        for k in keys_input:
            if k not in PLANNER_REGISTRY:
                print(f"[ERROR] Unknown planner '{k}'. Use --list to see options.")
                sys.exit(1)
            keys.append(k)

    test_planners(
        planner_keys=keys,
        seed=args.seed,
        max_steps=args.max_steps,
        config_path=args.config,
        save_path=args.save,
        grid_size_override=args.grid_size,
        robot_radius_override=args.robot_radius,
    )


if __name__ == "__main__":
    main()
