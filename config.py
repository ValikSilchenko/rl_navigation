"""
Модуль загрузки и валидации конфигурации с использованием Pydantic и YAML.
"""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, validator


class EnvironmentConfig(BaseModel):
    grid_size: int = 40
    cell_size: float = 0.5
    dt: float = 0.1
    max_steps: int = 500
    d_max: float = 10.0
    goal_radius: float = 0.5
    n_dynamic_objects: int = 3
    dynamic_obj_speed: float = 0.5
    local_grid_size: int = 11
    robot_safety_dist: float = 0.5

    @validator("local_grid_size")
    def local_grid_must_be_odd(cls, v):
        if v % 2 == 0:
            raise ValueError("local_grid_size must be odd")
        return v


class RobotConfig(BaseModel):
    v_max: float = 1.0
    omega_max: float = 1.5
    accel_max: float = 0.5
    alpha_max: float = 1.0
    radius: float = 0.3


class MazeConfig(BaseModel):
    wall_density: float = 0.3
    num_static_obstacles: int = 10
    min_passage_width: int = 2


class RewardConfig(BaseModel):
    k_goal: float = 100.0
    k_coll: float = 50.0
    k_time: float = 1.0
    k_change: float = 5.0
    k_path: float = 0.1
    lambda_time: float = 0.1
    lambda_path: float = 0.05


class WorldModelConfig(BaseModel):
    hidden_size: int = 256
    z_categories: int = 32
    z_classes: int = 32
    gru_layers: int = 1
    fc_hidden: int = 256
    learning_rate: float = 3e-4
    gamma_m: float = 0.95
    beta_rollout: float = 0.5
    lambda_reward: float = 1.0
    rollout_horizon: int = 5
    gumbel_tau: float = 1.0
    gumbel_tau_min: float = 0.1
    gumbel_tau_decay: float = 0.9999
    batch_size: int = 32
    sequence_length: int = 16
    load_best_model: bool = True


class ReplayBufferConfig(BaseModel):
    capacity: int = 100000
    min_size: int = 1000


class MPCConfig(BaseModel):
    horizon: int = 10
    gamma: float = 0.99
    num_actions: int = 5


class DispatcherConfig(BaseModel):
    error_threshold: float = 5.0
    sliding_window: int = 50
    fallback_penalty: float = -1.0


class TrainingConfig(BaseModel):
    num_episodes: int = 1000
    update_every_k_steps: int = 10
    num_updates_per_step: int = 4
    eval_every: int = 50
    save_every: int = 100
    log_dir: str = "logs"
    model_dir: str = "models"
    seed: int = 42
    use_one_seed: bool = False


class VisualizationConfig(BaseModel):
    enabled: bool = True
    render_every: int = 10
    save_plots: bool = True
    plot_dir: str = "plots"


class Config(BaseModel):
    """Корневая конфигурация всей системы."""
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    robot: RobotConfig = Field(default_factory=RobotConfig)
    maze: MazeConfig = Field(default_factory=MazeConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    world_model: WorldModelConfig = Field(default_factory=WorldModelConfig)
    replay_buffer: ReplayBufferConfig = Field(default_factory=ReplayBufferConfig)
    mpc: MPCConfig = Field(default_factory=MPCConfig)
    dispatcher: DispatcherConfig = Field(default_factory=DispatcherConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)

    @property
    def state_dim(self) -> int:
        """Общая размерность нормализованного вектора состояния: 3+2+3+n^2+4m."""
        n = self.environment.local_grid_size
        m = self.environment.n_dynamic_objects
        return 3 + 2 + 3 + n * n + 4 * m


def load_config(path: str = "config.yaml") -> Config:
    """Загрузка конфигурации из YAML-файла."""
    config_path = Path(path)
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if raw is None:
            raw = {}
        return Config(**raw)
    else:
        print(f"[WARNING] Config file '{path}' not found, using defaults.")
        return Config()
