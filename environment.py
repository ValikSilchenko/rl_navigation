"""
Среда навигации на основе Gymnasium.
Моделирует 2D пространство с лабиринтом, динамическими объектами и целевой точкой.
"""

import math
import random
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import Config
from maze_generator import generate_maze, find_free_positions


class NavigationEnv(gym.Env):
    """
    Среда навигации мобильного робота в лабиринте.

    Observation: нормализованный вектор состояния размерности state_dim.
    Action: дискретное действие 0..4, соответствующее выбору планировщика.

    Управление роботом осуществляется внешним планировщиком через set_velocity().
    Действие агента (выбор планировщика) передаётся через step().
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, config: Config, render_mode: Optional[str] = None):
        super().__init__()
        self.config = config
        self.render_mode = render_mode
        self.rng = np.random.default_rng(config.training.seed)

        # Параметры
        self.grid_size = config.environment.grid_size
        self.cell_size = config.environment.cell_size
        self.dt = config.environment.dt
        self.max_steps = config.environment.max_steps
        self.d_max = config.environment.d_max
        self.goal_radius = config.environment.goal_radius
        self.m = config.environment.n_dynamic_objects
        self.n = config.environment.local_grid_size
        self.v_max = config.robot.v_max
        self.omega_max = config.robot.omega_max
        self.accel_max = config.robot.accel_max
        self.robot_radius = config.robot.radius

        # Размер мира в метрах
        self.world_size = self.grid_size * self.cell_size

        # Пространства
        self.state_dim = config.state_dim
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.state_dim,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(config.mpc.num_actions)

        # Параметры вознаграждения
        self.rw = config.reward

        # Инициализация переменных состояния
        self.grid: Optional[np.ndarray] = None
        self.robot_x: float = 0.0
        self.robot_y: float = 0.0
        self.robot_theta: float = 0.0
        self.robot_v: float = 0.0
        self.robot_omega: float = 0.0
        self.goal_x: float = 0.0
        self.goal_y: float = 0.0
        self.dynamic_objects: list = []
        self.step_count: int = 0
        self.prev_action: int = -1
        self.done: bool = False
        self.collision: bool = False
        self.goal_reached: bool = False

        # Команды скорости от планировщика
        self._cmd_v: float = 0.0
        self._cmd_omega: float = 0.0

    def reset(
            self,
            seed: Optional[int] = None,
            options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Безопасное расстояние: 20 % от радиуса робота
        safety_distance = self.config.environment.robot_safety_dist

        # Генерация лабиринта
        self.grid = generate_maze(
            grid_size=self.grid_size,
            cell_size=self.cell_size,
            robot_radius=self.robot_radius,
            safety_distance=safety_distance,
            wall_density=self.config.maze.wall_density,
            num_static_obstacles=self.config.maze.num_static_obstacles,
            min_passage_width=self.config.maze.min_passage_width,
            rng=self.rng,
        )

        # Выбор безопасных позиций для робота, цели и динамических объектов
        num_needed = 2 + self.m
        positions = find_free_positions(
            grid=self.grid,
            cell_size=self.cell_size,
            robot_radius=self.robot_radius,
            safety_distance=safety_distance,
            num_positions=num_needed,
            min_distance_cells=max(3, self.grid_size // 5),
            rng=self.rng,
        )

        robot_cell = positions[0]
        goal_cell = positions[1]

        self.robot_x = (robot_cell[1] + 0.5) * self.cell_size
        self.robot_y = (robot_cell[0] + 0.5) * self.cell_size
        self.robot_theta = self.rng.uniform(-math.pi, math.pi)
        self.robot_v = 0.0
        self.robot_omega = 0.0

        self.goal_x = (goal_cell[1] + 0.5) * self.cell_size
        self.goal_y = (goal_cell[0] + 0.5) * self.cell_size

        # Динамические объекты
        self.dynamic_objects = []
        for i in range(self.m):
            if i + 2 < len(positions):
                cell = positions[i + 2]
                ox = (cell[1] + 0.5) * self.cell_size
                oy = (cell[0] + 0.5) * self.cell_size
            else:
                free = list(zip(*np.where(self.grid == 0)))
                idx = self.rng.integers(0, len(free))
                ox = (free[idx][1] + 0.5) * self.cell_size
                oy = (free[idx][0] + 0.5) * self.cell_size

            speed = self.config.environment.dynamic_obj_speed
            angle = self.rng.uniform(0, 2 * math.pi)
            vx = speed * math.cos(angle)
            vy = speed * math.sin(angle)
            self.dynamic_objects.append({
                "x": ox, "y": oy, "vx": vx, "vy": vy
            })

        self.step_count = 0
        self.prev_action = -1
        self.done = False
        self.collision = False
        self.goal_reached = False
        self._cmd_v = 0.0
        self._cmd_omega = 0.0

        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    def set_velocity(self, v: float, omega: float):
        """Установка команды скорости от планировщика."""
        self._cmd_v = np.clip(v, -self.v_max, self.v_max)
        self._cmd_omega = np.clip(omega, -self.omega_max, self.omega_max)

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Шаг среды. Действие — индекс планировщика (0..4).
        Скорость должна быть установлена через set_velocity() перед вызовом.
        """
        if self.done:
            obs = self._get_observation()
            return obs, 0.0, True, False, self._get_info()

        # Ограничение ускорения
        target_v = self._cmd_v
        target_omega = self._cmd_omega

        dv = target_v - self.robot_v
        dv = np.clip(dv, -self.accel_max * self.dt, self.accel_max * self.dt)
        self.robot_v += dv

        domega = target_omega - self.robot_omega
        domega = np.clip(domega, -self.config.robot.alpha_max * self.dt,
                         self.config.robot.alpha_max * self.dt)
        self.robot_omega += domega

        # Обновление позиции робота (кинематика дифф. привода)
        self.robot_theta += self.robot_omega * self.dt
        # Нормализация угла в [-pi, pi]
        self.robot_theta = (self.robot_theta + math.pi) % (2 * math.pi) - math.pi

        self.robot_x += self.robot_v * math.cos(self.robot_theta) * self.dt
        self.robot_y += self.robot_v * math.sin(self.robot_theta) * self.dt

        # Обновление динамических объектов
        self._update_dynamic_objects()

        # Проверка столкновений
        self.collision = self._check_collision()

        # Проверка достижения цели
        d_goal = math.sqrt(
            (self.robot_x - self.goal_x) ** 2 +
            (self.robot_y - self.goal_y) ** 2
        )
        self.goal_reached = d_goal < self.goal_radius

        # Вычисление вознаграждения
        reward = self._compute_reward(action, d_goal)

        # Обновление счётчика
        self.step_count += 1
        truncated = self.step_count >= self.max_steps
        terminated = self.collision or self.goal_reached

        self.done = terminated or truncated
        self.prev_action = action

        obs = self._get_observation()
        info = self._get_info()

        return obs, reward, terminated, truncated, info

    def _update_dynamic_objects(self):
        """Обновляет позиции динамических объектов с отражением от стен."""
        for obj in self.dynamic_objects:
            new_x = obj["x"] + obj["vx"] * self.dt
            new_y = obj["y"] + obj["vy"] * self.dt

            # Преобразование в координаты сетки
            gc = int(new_x / self.cell_size)
            gr = int(new_y / self.cell_size)

            # Если новая позиция в стене или за границей — отражаем
            if (gc < 0 or gc >= self.grid_size or
                    gr < 0 or gr >= self.grid_size or
                    self.grid[gr, gc] == 1):
                # Отражение: меняем направление
                obj["vx"] *= -1
                obj["vy"] *= -1
                # Случайное небольшое возмущение
                angle_pert = self.rng.uniform(-0.3, 0.3)
                speed = math.sqrt(obj["vx"] ** 2 + obj["vy"] ** 2)
                angle = math.atan2(obj["vy"], obj["vx"]) + angle_pert
                obj["vx"] = speed * math.cos(angle)
                obj["vy"] = speed * math.sin(angle)
            else:
                obj["x"] = new_x
                obj["y"] = new_y

    def _check_collision(self) -> bool:
        """Проверяет столкновение робота со стенами и статическими препятствиями."""
        # Проверка границ мира
        if (self.robot_x < self.robot_radius or
                self.robot_x >= self.world_size - self.robot_radius or
                self.robot_y < self.robot_radius or
                self.robot_y >= self.world_size - self.robot_radius):
            return True

        # Проверка столкновения со стенами/препятствиями
        # Проверяем ячейки вокруг робота
        r_cells = int(math.ceil(self.robot_radius / self.cell_size)) + 1
        gc = int(self.robot_x / self.cell_size)
        gr = int(self.robot_y / self.cell_size)

        for dr in range(-r_cells, r_cells + 1):
            for dc in range(-r_cells, r_cells + 1):
                nr, nc = gr + dr, gc + dc
                if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                    if self.grid[nr, nc] in (1, 2):  # Стена или статическое препятствие
                        # Центр ячейки
                        cx = (nc + 0.5) * self.cell_size
                        cy = (nr + 0.5) * self.cell_size
                        # Расстояние от робота до центра ячейки
                        dist = math.sqrt(
                            (self.robot_x - cx) ** 2 +
                            (self.robot_y - cy) ** 2
                        )
                        if dist < self.robot_radius + self.cell_size * 0.5:
                            return True

        # Столкновение с динамическими объектами
        for obj in self.dynamic_objects:
            dist = math.sqrt(
                (self.robot_x - obj["x"]) ** 2 +
                (self.robot_y - obj["y"]) ** 2
            )
            if dist < self.robot_radius * 2:  # Предполагаем аналогичный радиус
                return True

        return False

    def _compute_reward(self, action: int, d_goal: float) -> float:
        """Вычисляет вознаграждение R(s, a)."""
        r_goal = 1.0 if self.goal_reached else 0.0
        r_coll = -1.0 if self.collision else 0.0
        r_time = -self.rw.lambda_time * self.dt
        r_change = -1.0 if (self.prev_action >= 0 and action != self.prev_action) else 0.0
        dl = abs(self.robot_v) * self.dt
        r_path = -self.rw.lambda_path * dl

        reward = (
                self.rw.k_goal * r_goal +
                self.rw.k_coll * r_coll +
                self.rw.k_time * r_time +
                self.rw.k_change * r_change +
                self.rw.k_path * r_path
        )
        return reward

    def _get_observation(self) -> np.ndarray:
        """Формирует нормализованный вектор состояния."""
        obs = np.zeros(self.state_dim, dtype=np.float32)
        idx = 0

        # Положение робота (нормализовано)
        obs[idx] = self.robot_x / self.d_max
        obs[idx + 1] = self.robot_y / self.d_max
        obs[idx + 2] = self.robot_theta / math.pi
        idx += 3

        # Скорость робота
        obs[idx] = self.robot_v / self.v_max if self.v_max > 0 else 0.0
        obs[idx + 1] = self.robot_omega / self.omega_max if self.omega_max > 0 else 0.0
        idx += 2

        # Относительное положение цели
        dx_goal = self.goal_x - self.robot_x
        dy_goal = self.goal_y - self.robot_y
        d_goal = math.sqrt(dx_goal ** 2 + dy_goal ** 2)
        obs[idx] = dx_goal / self.d_max
        obs[idx + 1] = dy_goal / self.d_max
        obs[idx + 2] = d_goal / self.d_max
        idx += 3

        # Локальная сетка занятости n×n
        half_n = self.n // 2
        gc = int(self.robot_x / self.cell_size)
        gr = int(self.robot_y / self.cell_size)

        local_grid = np.zeros((self.n, self.n), dtype=np.float32)
        for di in range(-half_n, half_n + 1):
            for dj in range(-half_n, half_n + 1):
                ni, nj = gr + di, gc + dj
                li, lj = di + half_n, dj + half_n
                if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                    if self.grid[ni, nj] in (1, 2):
                        local_grid[li, lj] = 1.0
                    else:
                        local_grid[li, lj] = 0.0
                else:
                    local_grid[li, lj] = 1.0  # За границей — стена

        # Нормализация сетки: 0 -> -1, 1 -> +1
        local_grid_norm = local_grid * 2.0 - 1.0
        obs[idx:idx + self.n * self.n] = local_grid_norm.flatten()
        idx += self.n * self.n

        # Динамические объекты
        for i in range(self.m):
            if i < len(self.dynamic_objects):
                obj = self.dynamic_objects[i]
                obs[idx] = (obj["x"] - self.robot_x) / self.d_max
                obs[idx + 1] = (obj["y"] - self.robot_y) / self.d_max
                obs[idx + 2] = obj["vx"] / self.d_max
                obs[idx + 3] = obj["vy"] / self.d_max
            else:
                obs[idx:idx + 4] = 0.0
            idx += 4

        # Клипирование
        obs = np.clip(obs, -1.0, 1.0)
        return obs

    def _get_info(self) -> Dict[str, Any]:
        return {
            "step": self.step_count,
            "robot_pos": (self.robot_x, self.robot_y, self.robot_theta),
            "goal_pos": (self.goal_x, self.goal_y),
            "collision": self.collision,
            "goal_reached": self.goal_reached,
            "d_goal": math.sqrt(
                (self.robot_x - self.goal_x) ** 2 +
                (self.robot_y - self.goal_y) ** 2
            ),
        }

    def get_static_map(self) -> np.ndarray:
        """Возвращает копию статической карты."""
        return self.grid.copy()

    def get_goal(self) -> Tuple[float, float]:
        """Возвращает координаты цели."""
        return (self.goal_x, self.goal_y)

    def get_robot_state_raw(self) -> Dict[str, Any]:
        """Возвращает ненормализованное состояние робота для планировщиков."""
        return {
            "x": self.robot_x,
            "y": self.robot_y,
            "theta": self.robot_theta,
            "v": self.robot_v,
            "omega": self.robot_omega,
            "goal_x": self.goal_x,
            "goal_y": self.goal_y,
        }

    def get_robot_limits(self) -> Dict[str, float]:
        """Возвращает ограничения робота."""
        return {
            "v_max": self.v_max,
            "omega_max": self.omega_max,
            "accel_max": self.accel_max,
            "alpha_max": self.config.robot.alpha_max,
            "radius": self.robot_radius,
            "dt": self.dt,
            "cell_size": self.cell_size,
        }

    def render(self):
        """Базовый рендер — возвращает RGB-массив карты."""
        if self.grid is None:
            return None

        # Создаём цветное изображение
        img = np.zeros((self.grid_size, self.grid_size, 3), dtype=np.uint8)

        # Стены — серые
        img[self.grid == 1] = [128, 128, 128]
        # Статические препятствия — тёмно-красные
        img[self.grid == 2] = [139, 69, 19]
        # Свободное пространство — белое
        img[self.grid == 0] = [255, 255, 255]

        # Робот — синий
        gr = int(self.robot_y / self.cell_size)
        gc = int(self.robot_x / self.cell_size)
        if 0 <= gr < self.grid_size and 0 <= gc < self.grid_size:
            r_px = max(1, int(self.robot_radius / self.cell_size))
            for dr in range(-r_px, r_px + 1):
                for dc in range(-r_px, r_px + 1):
                    if (0 <= gr + dr < self.grid_size and
                            0 <= gc + dc < self.grid_size):
                        img[gr + dr, gc + dc] = [0, 0, 255]

        # Цель — зелёная
        ggr = int(self.goal_y / self.cell_size)
        ggc = int(self.goal_x / self.cell_size)
        if 0 <= ggr < self.grid_size and 0 <= ggc < self.grid_size:
            for dr in range(-1, 2):
                for dc in range(-1, 2):
                    if (0 <= ggr + dr < self.grid_size and
                            0 <= ggc + dc < self.grid_size):
                        img[ggr + dr, ggc + dc] = [0, 255, 0]

        # Динамические объекты — красные
        for obj in self.dynamic_objects:
            ogr = int(obj["y"] / self.cell_size)
            ogc = int(obj["x"] / self.cell_size)
            if 0 <= ogr < self.grid_size and 0 <= ogc < self.grid_size:
                img[ogr, ogc] = [255, 0, 0]

        return img
