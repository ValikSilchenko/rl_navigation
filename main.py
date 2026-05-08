"""
Точка входа в систему гибридной навигации мобильного робота.
Загружает конфигурацию и запускает обучение.
"""

import argparse
import sys

from config import load_config
from train import train


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid Navigation System for Mobile Robot"
    )
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="Path to configuration YAML file (default: config.yaml)"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed from config"
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Override number of training episodes"
    )
    parser.add_argument(
        "--no-viz", action="store_true",
        help="Disable visualization"
    )

    args = parser.parse_args()

    # Загрузка конфигурации
    print(f"[INFO] Loading config from: {args.config}")
    config = load_config(args.config)

    # Переопределения из аргументов командной строки
    if args.seed is not None:
        config.training.seed = args.seed
        print(f"[INFO] Seed overridden to: {args.seed}")

    if args.episodes is not None:
        config.training.num_episodes = args.episodes
        print(f"[INFO] Num episodes overridden to: {args.episodes}")

    if args.no_viz:
        config.visualization.enabled = False
        print("[INFO] Visualization disabled")

    # Вывод информации о конфигурации
    print("\n" + "=" * 60)
    print("HYBRID NAVIGATION SYSTEM — CONFIGURATION")
    print("=" * 60)
    print(f"  Grid size:           {config.environment.grid_size}x{config.environment.grid_size}")
    print(f"  Cell size:           {config.environment.cell_size} m")
    print(f"  Local grid:          {config.environment.local_grid_size}x{config.environment.local_grid_size}")
    print(f"  Dynamic objects:     {config.environment.n_dynamic_objects}")
    print(f"  State dimension:     {config.state_dim}")
    print(f"  v_max:               {config.robot.v_max} m/s")
    print(f"  omega_max:           {config.robot.omega_max} rad/s")
    print(f"  RSSM hidden size:    {config.world_model.hidden_size}")
    print(f"  Z categories:        {config.world_model.z_categories}")
    print(f"  Z classes:           {config.world_model.z_classes}")
    print(f"  MPC horizon:         {config.mpc.horizon}")
    print(f"  Buffer capacity:     {config.replay_buffer.capacity}")
    print(f"  Num episodes:        {config.training.num_episodes}")
    print(f"  Seed:                {config.training.seed}")
    print("=" * 60 + "\n")

    # Запуск обучения
    try:
        train(config)
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[ERROR] Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
