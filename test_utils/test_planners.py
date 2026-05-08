"""
Тест планировщиков: создаёт среду, генерирует карту, запускает выбранный
планировщик пошагово и визуализирует полученную траекторию.

Запуск:
    python test_planners.py                         # все планировщики на одной карте
    python test_planners.py --planner astar         # только A*
    python test_planners.py --planner dwa rrt_star  # DWA и RRT*
    python test_planners.py --max-steps 300         # ограничить число шагов
    python test_planners.py --seed 77 --save        # сохранить без показа
    python test_planners.py --animate               # пошаговая анимация

Доступные имена планировщиков:
    astar, dstar_lite, rrt_star, dwa, teb, all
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
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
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
    BasePlanner,
)

# ---------------------------------------------------------------------------
#  Реестр планировщиков
# ---------------------------------------------------------------------------

PLANNER_REGISTRY = {
    "astar": {
        "class": AStarPlanner,
        "label": "A*",
        "color": "royalblue",
        "description": "Global grid-based shortest path",
    },
    "dstar_lite": {
        "class": DStarLitePlanner,
        "label": "D* Lite",
        "color": "seagreen",
        "description": "Incremental replanning on dynamic maps",
    },
    "rrt_star": {
        "class": RRTStarPlanner,
        "label": "RRT*",
        "color": "darkorange",
        "description": "Sampling-based planning in continuous space",
    },
    "dwa": {
        "class": DWAPlanner,
        "label": "DWA",
        "color": "crimson",
        "description": "Reactive local planner (Dynamic Window)",
    },
    "teb": {
        "class": TEBPlanner,
        "label": "TEB",
        "color": "mediumorchid",
        "description": "Time-optimal elastic band optimisation",
    },
}


# ---------------------------------------------------------------------------
#  Запуск одного планировщика
# ---------------------------------------------------------------------------

def run_planner(
    env: NavigationEnv,
    planner: BasePlanner,
    max_steps: int,
    dt: float,
) -> Dict:
    """
    Запускает планировщик пошагово, возвращает данные эпизода.

    Returns:
        dict с ключами:
            trajectory  — [(x, y, theta), ...]
            velocities  — [(v, omega), ...]
            collisions  — [bool, ...]
            goal_reached — bool
            total_steps  — int
            total_dist   — float
            elapsed_sec  — float
    """
    trajectory: List[Tuple[float, float, float]] = []
    velocities: List[Tuple[float, float]] = []
    collisions: List[bool] = []

    robot = env.get_robot_state_raw()
    trajectory.append((robot["x"], robot["y"], robot["theta"]))

    goal_reached = False
    total_dist = 0.0
    t_start = time.perf_counter()

    for step in range(max_steps):
        robot = env.get_robot_state_raw()
        result = planner.plan(robot)

        if result is None:
            # Планировщик не нашёл путь — пытаемся остановиться
            v, omega = 0.0, 0.0
        else:
            v, omega = result

        velocities.append((v, omega))

        env.set_velocity(v, omega)
        # action=0 — фиктивный, нам важна только физика
        obs, reward, terminated, truncated, info = env.step(0)

        rx, ry, rtheta = info["robot_pos"]
        trajectory.append((rx, ry, rtheta))
        collisions.append(info["collision"])
        total_dist += abs(v) * dt

        if info["goal_reached"]:
            goal_reached = True
            break
        if info["collision"]:
            break

    elapsed = time.perf_counter() - t_start

    return {
        "trajectory": trajectory,
        "velocities": velocities,
        "collisions": collisions,
        "goal_reached": goal_reached,
        "total_steps": len(velocities),
        "total_dist": total_dist,
        "elapsed_sec": elapsed,
    }


# ---------------------------------------------------------------------------
#  Визуализация результатов одного планировщика
# ---------------------------------------------------------------------------

def draw_result(
    ax: plt.Axes,
    env: NavigationEnv,
    result: Dict,
    planner_key: str,
    seed: int,
):
    """Рисует карту + траекторию + метрики на одном axes."""
    info = PLANNER_REGISTRY[planner_key]
    color = info["color"]
    label = info["label"]
    grid = env.get_static_map()
    cs = env.cell_size
    gs = env.grid_size
    rr = env.robot_radius

    # --- Карта ---
    rgb = np.ones((gs, gs, 3), dtype=np.float64)
    rgb[grid == 1] = [0.22, 0.22, 0.22]
    rgb[grid == 2] = [0.72, 0.38, 0.12]
    extent = [0, gs * cs, gs * cs, 0]
    ax.imshow(rgb, origin="upper", extent=extent, interpolation="nearest")

    # Тонкая сетка
    for i in range(gs + 1):
        ax.axhline(y=i * cs, color="gray", lw=0.1, alpha=0.3)
        ax.axvline(x=i * cs, color="gray", lw=0.1, alpha=0.3)

    # --- Траектория (градиентная окраска по времени) ---
    traj = result["trajectory"]
    if len(traj) >= 2:
        xs = [p[0] for p in traj]
        ys = [p[1] for p in traj]

        # LineCollection с цветом от светлого к тёмному
        points = np.array(list(zip(xs, ys))).reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        # Нормализация по номеру шага
        norm = Normalize(vmin=0, vmax=len(segments))
        # Создаём colormap от белого к цвету планировщика
        from matplotlib.colors import LinearSegmentedColormap, to_rgba
        c_start = np.array([1.0, 1.0, 1.0, 0.4])
        c_end = np.array(to_rgba(color))
        c_end[3] = 0.95
        cmap = LinearSegmentedColormap.from_list(
            "traj", [c_start, c_end], N=256
        )

        lc = LineCollection(segments, cmap=cmap, norm=norm, linewidths=2.0,
                            zorder=8)
        lc.set_array(np.arange(len(segments)))
        ax.add_collection(lc)

        # Начальная позиция
        ax.plot(xs[0], ys[0], "o", color="lime", markersize=10,
                markeredgecolor="darkgreen", markeredgewidth=1.0,
                zorder=12, label="Start")

        # Конечная позиция
        end_marker = "s" if result["goal_reached"] else "X"
        end_color = "lime" if result["goal_reached"] else "red"
        ax.plot(xs[-1], ys[-1], end_marker, color=end_color, markersize=10,
                markeredgecolor="black", markeredgewidth=0.8,
                zorder=12, label="End")

        # Контур робота в конечной позиции
        robot_circle = plt.Circle(
            (xs[-1], ys[-1]), rr, fill=False, edgecolor=color,
            linewidth=1.5, linestyle="--", alpha=0.7, zorder=11,
        )
        ax.add_patch(robot_circle)

        # Направление в нескольких точках
        arrow_step = max(1, len(traj) // 12)
        for i in range(0, len(traj), arrow_step):
            px, py, pth = traj[i]
            adx = rr * 1.5 * math.cos(pth)
            ady = rr * 1.5 * math.sin(pth)
            ax.annotate(
                "", xy=(px + adx, py + ady), xytext=(px, py),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.0,
                                alpha=0.5),
                zorder=9,
            )

    # --- Цель ---
    gx, gy = env.goal_x, env.goal_y
    ax.plot(gx, gy, "*", color="gold", markersize=18,
            markeredgecolor="darkgoldenrod", markeredgewidth=0.8, zorder=12)
    goal_c = plt.Circle(
        (gx, gy), env.goal_radius, fill=False, edgecolor="gold",
        linestyle="--", lw=1.2, alpha=0.6, zorder=9,
    )
    ax.add_patch(goal_c)

    # --- Динамические объекты ---
    for obj in env.dynamic_objects:
        ax.plot(obj["x"], obj["y"], "o", color="red", markersize=5,
                markeredgecolor="darkred", markeredgewidth=0.4, zorder=10)

    # --- Столкновения ---
    for i, coll in enumerate(result["collisions"]):
        if coll and i + 1 < len(traj):
            cx, cy, _ = traj[i + 1]
            ax.plot(cx, cy, "x", color="red", markersize=12,
                    markeredgewidth=2.5, zorder=13)

    # --- Заголовок с метриками ---
    status = "✓ GOAL" if result["goal_reached"] else (
        "✗ COLLISION" if any(result["collisions"]) else "✗ TIMEOUT"
    )
    title = (
        f"{label}  [{status}]  seed={seed}\n"
        f"steps={result['total_steps']}  "
        f"dist={result['total_dist']:.1f}m  "
        f"time={result['elapsed_sec'] * 1000:.0f}ms"
    )
    title_color = "green" if result["goal_reached"] else "red"
    ax.set_title(title, fontsize=9, pad=6, color=title_color, fontweight="bold")

    ax.set_xlabel("X (m)", fontsize=7)
    ax.set_ylabel("Y (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal")
    ax.set_xlim(0, gs * cs)
    ax.set_ylim(gs * cs, 0)


# ---------------------------------------------------------------------------
#  Визуализация скоростей
# ---------------------------------------------------------------------------

def draw_velocity_profile(
    ax_v: plt.Axes,
    ax_w: plt.Axes,
    result: Dict,
    planner_key: str,
    dt: float,
):
    """Рисует профиль линейной и угловой скорости по шагам."""
    info = PLANNER_REGISTRY[planner_key]
    color = info["color"]
    label = info["label"]

    vels = result["velocities"]
    if not vels:
        return

    steps = np.arange(len(vels))
    times = steps * dt
    vs = [v for v, _ in vels]
    ws = [w for _, w in vels]

    ax_v.plot(times, vs, color=color, lw=1.2, alpha=0.85, label=label)
    ax_v.set_ylabel("v (m/s)", fontsize=7)
    ax_v.tick_params(labelsize=6)
    ax_v.grid(True, alpha=0.25)
    ax_v.legend(fontsize=6, loc="upper right")

    ax_w.plot(times, ws, color=color, lw=1.2, alpha=0.85, label=label)
    ax_w.set_ylabel("ω (rad/s)", fontsize=7)
    ax_w.set_xlabel("Time (s)", fontsize=7)
    ax_w.tick_params(labelsize=6)
    ax_w.grid(True, alpha=0.25)
    ax_w.legend(fontsize=6, loc="upper right")


# ---------------------------------------------------------------------------
#  Основная логика
# ---------------------------------------------------------------------------

def test_planners(
    planner_keys: List[str],
    seed: int,
    max_steps: int,
    config_path: str,
    save_path: str,
    grid_size_override: int,
    robot_radius_override: float,
    animate: bool,
):
    """Запускает выбранные планировщики и визуализирует результат."""
    config = load_config(config_path)

    if grid_size_override > 0:
        config.environment.grid_size = grid_size_override
    if robot_radius_override > 0:
        config.robot.radius = robot_radius_override
    config.environment.max_steps = max_steps

    n_planners = len(planner_keys)

    # --- Раскладка ---
    # Верхний ряд — карты с траекториями
    # Нижние два ряда — профили v и ω
    if n_planners <= 3:
        cols = n_planners
    elif n_planners <= 5:
        cols = n_planners
    else:
        cols = 5

    fig = plt.figure(figsize=(cols * 5.5, 14))

    # gridspec: верх = карты (2/3 высоты), низ = графики скоростей (1/3)
    gs_layout = fig.add_gridspec(
        3, cols, height_ratios=[5, 1.2, 1.2], hspace=0.35, wspace=0.3
    )

    env = NavigationEnv(config)

    print(f"\n{'=' * 70}")
    print(f"  PLANNER TEST")
    print(f"{'=' * 70}")
    print(f"  Grid:           {config.environment.grid_size}×{config.environment.grid_size}")
    print(f"  Cell size:      {config.environment.cell_size} m")
    print(f"  Robot radius:   {config.robot.radius} m")
    print(f"  Max steps:      {max_steps}")
    print(f"  Seed:           {seed}")
    print(f"  Planners:       {', '.join(planner_keys)}")
    print(f"{'=' * 70}\n")

    # Создаём одну карту и используем её для всех планировщиков
    # (чтобы сравнение было честным)
    state_first, info_first = env.reset(seed=seed)
    shared_grid = env.get_static_map()
    shared_goal = env.get_goal()
    shared_robot_limits = env.get_robot_limits()

    # Сохраняем начальные позиции для воспроизведения
    start_x, start_y, start_theta = env.robot_x, env.robot_y, env.robot_theta
    start_v, start_omega = env.robot_v, env.robot_omega
    dyn_objects_snapshot = [dict(o) for o in env.dynamic_objects]

    results = {}

    for idx, key in enumerate(planner_keys):
        pinfo = PLANNER_REGISTRY[key]
        print(f"  [{idx + 1}/{n_planners}] Running {pinfo['label']}...", end="  ", flush=True)

        # Сброс среды в то же начальное состояние
        env.reset(seed=seed)
        # Перезаписываем позиции, чтобы гарантировать идентичность
        env.robot_x = start_x
        env.robot_y = start_y
        env.robot_theta = start_theta
        env.robot_v = start_v
        env.robot_omega = start_omega
        env.dynamic_objects = [dict(o) for o in dyn_objects_snapshot]
        env.grid = shared_grid.copy()
        env.goal_x, env.goal_y = shared_goal
        env.step_count = 0
        env.done = False
        env.collision = False
        env.goal_reached = False

        # Создаём планировщик
        planner = pinfo["class"](
            static_map=shared_grid,
            goal=shared_goal,
            robot_limits=shared_robot_limits,
        )

        result = run_planner(env, planner, max_steps, config.environment.dt)
        results[key] = result

        status = "GOAL ✓" if result["goal_reached"] else (
            "COLLISION ✗" if any(result["collisions"]) else "TIMEOUT ✗"
        )
        print(
            f"{status}   steps={result['total_steps']:4d}   "
            f"dist={result['total_dist']:6.1f}m   "
            f"compute={result['elapsed_sec'] * 1000:6.0f}ms"
        )

    # --------------- Отрисовка ---------------
    print(f"\n  Drawing results...", flush=True)

    for idx, key in enumerate(planner_keys):
        col = idx % cols

        # Карта + траектория
        ax_map = fig.add_subplot(gs_layout[0, col])

        # Нужно снова сбросить среду чтобы env хранил правильные координаты
        env.reset(seed=seed)
        env.robot_x = start_x
        env.robot_y = start_y
        env.robot_theta = start_theta
        env.grid = shared_grid.copy()
        env.goal_x, env.goal_y = shared_goal
        env.dynamic_objects = [dict(o) for o in dyn_objects_snapshot]

        draw_result(ax_map, env, results[key], key, seed)

        # Профиль v
        ax_v = fig.add_subplot(gs_layout[1, col])
        ax_w = fig.add_subplot(gs_layout[2, col])
        draw_velocity_profile(ax_v, ax_w, results[key], key, config.environment.dt)

    # --- Общая легенда ---
    legend_elements = [
        mpatches.Patch(facecolor="white", edgecolor="gray", label="Free"),
        mpatches.Patch(facecolor=[0.22, 0.22, 0.22], label="Wall"),
        mpatches.Patch(facecolor=[0.72, 0.38, 0.12], label="Obstacle"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="lime",
                    markersize=8, label="Start"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
                    markersize=10, label="Goal"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="red",
                    markersize=8, label="Collision"),
    ]
    fig.legend(
        handles=legend_elements, loc="lower center", ncol=6,
        fontsize=8, framealpha=0.9, bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        f"Planner Comparison — seed={seed}   "
        f"grid={config.environment.grid_size}×{config.environment.grid_size}   "
        f"robot⌀={2 * config.robot.radius:.2f}m   "
        f"max_steps={max_steps}",
        fontsize=12, fontweight="bold", y=1.01,
    )

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.05)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"\n  [SAVED] {save_path}")
    else:
        print(f"\n  Showing results — close window to exit")
        plt.show()

    plt.close(fig)

    # --- Сводная таблица ---
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY")
    print(f"{'=' * 70}")
    print(f"  {'Planner':<12} {'Status':<12} {'Steps':>6} {'Dist(m)':>8} "
          f"{'Time(ms)':>9} {'Avg v':>7} {'Avg |ω|':>8}")
    print(f"  {'-' * 65}")

    for key in planner_keys:
        r = results[key]
        pinfo = PLANNER_REGISTRY[key]
        status = "GOAL" if r["goal_reached"] else (
            "COLLISION" if any(r["collisions"]) else "TIMEOUT"
        )
        avg_v = np.mean([abs(v) for v, _ in r["velocities"]]) if r["velocities"] else 0
        avg_w = np.mean([abs(w) for _, w in r["velocities"]]) if r["velocities"] else 0

        print(
            f"  {pinfo['label']:<12} {status:<12} {r['total_steps']:>6} "
            f"{r['total_dist']:>8.1f} {r['elapsed_sec'] * 1000:>9.0f} "
            f"{avg_v:>7.2f} {avg_w:>8.2f}"
        )

    print(f"{'=' * 70}\n")

    # --- Анимация (опционально) ---
    if animate:
        _animate_planners(env, results, planner_keys, config, seed,
                          shared_grid, shared_goal, dyn_objects_snapshot,
                          start_x, start_y, start_theta)


# ---------------------------------------------------------------------------
#  Пошаговая анимация
# ---------------------------------------------------------------------------

def _animate_planners(
    env: NavigationEnv,
    results: Dict[str, Dict],
    planner_keys: List[str],
    config: Config,
    seed: int,
    grid: np.ndarray,
    goal: Tuple[float, float],
    dyn_objects: list,
    sx: float, sy: float, sth: float,
):
    """Анимация: пошагово показывает движение робота для каждого планировщика."""
    print("  [ANIMATE] Starting step-by-step animation...")
    print("  Close the window to stop.\n")

    cs = config.environment.cell_size
    gs = config.environment.grid_size
    rr = config.robot.radius

    max_traj_len = max(len(r["trajectory"]) for r in results.values())
    n = len(planner_keys)

    fig, axes = plt.subplots(1, n, figsize=(n * 5.5, 5.5))
    if n == 1:
        axes = [axes]

    plt.ion()

    for step in range(max_traj_len):
        for idx, key in enumerate(planner_keys):
            ax = axes[idx]
            ax.clear()

            pinfo = PLANNER_REGISTRY[key]
            traj = results[key]["trajectory"]
            color = pinfo["color"]

            # Карта
            rgb = np.ones((gs, gs, 3), dtype=np.float64)
            rgb[grid == 1] = [0.22, 0.22, 0.22]
            rgb[grid == 2] = [0.72, 0.38, 0.12]
            extent = [0, gs * cs, gs * cs, 0]
            ax.imshow(rgb, origin="upper", extent=extent, interpolation="nearest")

            # Цель
            ax.plot(goal[0], goal[1], "*", color="gold", markersize=14,
                    markeredgecolor="darkgoldenrod", markeredgewidth=0.7, zorder=10)

            # Траектория до текущего шага
            end = min(step + 1, len(traj))
            xs = [p[0] for p in traj[:end]]
            ys = [p[1] for p in traj[:end]]

            if len(xs) >= 2:
                ax.plot(xs, ys, color=color, lw=1.5, alpha=0.6, zorder=8)

            # Текущая позиция робота
            if end > 0:
                cx, cy, cth = traj[end - 1]
                robot_c = plt.Circle(
                    (cx, cy), rr, color=color, alpha=0.8, zorder=11,
                )
                ax.add_patch(robot_c)
                arr = rr * 2.0
                ax.annotate(
                    "", xy=(cx + arr * math.cos(cth), cy + arr * math.sin(cth)),
                    xytext=(cx, cy),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
                    zorder=12,
                )

            # Стартовая точка
            ax.plot(sx, sy, "o", color="lime", markersize=8,
                    markeredgecolor="darkgreen", markeredgewidth=0.8, zorder=10)

            ax.set_title(f"{pinfo['label']}  step={end - 1}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(0, gs * cs)
            ax.set_ylim(gs * cs, 0)
            ax.tick_params(labelsize=5)

        fig.suptitle(f"Step {step}/{max_traj_len - 1}", fontsize=11)
        plt.tight_layout()
        plt.pause(0.03)

    plt.ioff()
    print("  [ANIMATE] Done. Close the window.")
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main():
    all_keys = list(PLANNER_REGISTRY.keys())

    parser = argparse.ArgumentParser(
        description="Test and visualise path planners",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Available planners:\n"
            + "\n".join(
                f"  {k:<14} {v['label']:<10} — {v['description']}"
                for k, v in PLANNER_REGISTRY.items()
            )
            + "\n  all            Run all planners"
        ),
    )
    parser.add_argument(
        "--planner", nargs="*", default=["all"],
        help="Planner(s) to test (default: all)"
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--config", type=str, default="../config.yaml")
    parser.add_argument("--save", type=str, default="",
                        help="Save figure (e.g. --save planners.png)")
    parser.add_argument("--grid-size", type=int, default=0)
    parser.add_argument("--robot-radius", type=float, default=0.0)
    parser.add_argument("--animate", action="store_true",
                        help="Show step-by-step animation")

    args = parser.parse_args()

    # Разбор имён планировщиков
    chosen = []
    for name in args.planner:
        name = name.lower().strip()
        if name == "all":
            chosen = all_keys
            break
        elif name in PLANNER_REGISTRY:
            chosen.append(name)
        else:
            print(f"[ERROR] Unknown planner '{name}'. "
                  f"Choose from: {', '.join(all_keys)}, all")
            sys.exit(1)

    if not chosen:
        chosen = all_keys

    test_planners(
        planner_keys=chosen,
        seed=args.seed,
        max_steps=args.max_steps,
        config_path=args.config,
        save_path=args.save,
        grid_size_override=args.grid_size,
        robot_radius_override=args.robot_radius,
        animate=args.animate,
    )


if __name__ == "__main__":
    main()
