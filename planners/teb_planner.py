"""
Планировщик TEB (Timed Elastic Band) — локальная оптимизация траектории.
Упрощённая реализация: создаёт начальную траекторию к цели и
итеративно оптимизирует её с учётом препятствий, кинематики и времени.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_planner import BasePlanner


class TEBPlanner(BasePlanner):
    """
    Timed Elastic Band планировщик.
    Оптимизирует траекторию как набор временных поз,
    минимизируя функционал, учитывающий:
    - расстояние до препятствий
    - кинематические ограничения
    - время прохождения
    - гладкость траектории
    """

    def __init__(
        self,
        static_map: np.ndarray,
        goal: Tuple[float, float],
        robot_limits: Dict[str, float],
    ):
        self.static_map = static_map.copy()
        self.goal = goal
        self.limits = robot_limits
        self.cell_size = robot_limits["cell_size"]
        self.v_max = robot_limits["v_max"]
        self.omega_max = robot_limits["omega_max"]
        self.dt = robot_limits["dt"]
        self.robot_radius = robot_limits["radius"]

        self.obstacle_map = (static_map >= 1).astype(np.int32)
        rows, cols = self.obstacle_map.shape
        self.world_w = cols * self.cell_size
        self.world_h = rows * self.cell_size

        # Параметры TEB
        self.num_poses = 15             # Число промежуточных поз
        self.optimization_iters = 30    # Число итераций оптимизации
        self.lr = 0.05                  # Шаг оптимизации

        # Веса
        self.w_obstacle = 5.0
        self.w_kinematics = 2.0
        self.w_time = 0.5
        self.w_smooth = 1.0

        self.band: Optional[np.ndarray] = None  # (num_poses, 3): x, y, theta
        self.time_diffs: Optional[np.ndarray] = None
        self.current_pose_idx: int = 0

    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        self.static_map = static_map.copy()
        self.goal = goal
        self.obstacle_map = (static_map >= 1).astype(np.int32)
        rows, cols = self.obstacle_map.shape
        self.world_w = cols * self.cell_size
        self.world_h = rows * self.cell_size
        self.band = None
        self.time_diffs = None
        self.current_pose_idx = 0

    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        x = current_state["x"]
        y = current_state["y"]
        theta = current_state["theta"]
        gx, gy = self.goal

        if self.band is None or self.current_pose_idx >= self.num_poses - 1:
            self._initialize_band(x, y, theta, gx, gy)
            self._optimize_band()
            self.current_pose_idx = 0

        return self._extract_command(x, y, theta)

    def _initialize_band(
        self, x: float, y: float, theta: float,
        gx: float, gy: float,
    ):
        """Инициализирует elastic band как прямую линию от робота до цели."""
        self.band = np.zeros((self.num_poses, 3))
        for i in range(self.num_poses):
            t = i / max(1, self.num_poses - 1)
            self.band[i, 0] = x + t * (gx - x)
            self.band[i, 1] = y + t * (gy - y)
            self.band[i, 2] = theta + t * (
                math.atan2(gy - y, gx - x) - theta
            )

        # Время между позами
        total_dist = math.sqrt((gx - x)**2 + (gy - y)**2)
        dt_per_segment = max(
            self.dt,
            total_dist / (self.v_max * max(1, self.num_poses - 1))
        )
        self.time_diffs = np.full(self.num_poses - 1, dt_per_segment)

    def _optimize_band(self):
        """Оптимизирует elastic band градиентным спуском."""
        if self.band is None:
            return

        for iteration in range(self.optimization_iters):
            gradients = np.zeros_like(self.band)

            for i in range(1, self.num_poses - 1):  # Не двигаем начало и конец
                px, py, ptheta = self.band[i]

                # 1. Градиент от препятствий (отталкивание)
                obs_grad = self._obstacle_gradient(px, py)
                gradients[i, 0] += self.w_obstacle * obs_grad[0]
                gradients[i, 1] += self.w_obstacle * obs_grad[1]

                # 2. Гладкость: минимизируем отклонение от линии между соседями
                prev = self.band[i - 1]
                next_ = self.band[i + 1]
                midpoint_x = (prev[0] + next_[0]) / 2
                midpoint_y = (prev[1] + next_[1]) / 2
                gradients[i, 0] += self.w_smooth * (midpoint_x - px)
                gradients[i, 1] += self.w_smooth * (midpoint_y - py)

                # 3. Кинематические ограничения
                if i > 0:
                    dx = px - prev[0]
                    dy = py - prev[1]
                    dist = math.sqrt(dx**2 + dy**2)
                    dt_seg = self.time_diffs[i - 1]
                    speed = dist / max(dt_seg, 1e-6)
                    if speed > self.v_max:
                        # Сжимаем к предыдущей
                        excess = (speed - self.v_max) / speed
                        gradients[i, 0] -= self.w_kinematics * excess * dx
                        gradients[i, 1] -= self.w_kinematics * excess * dy

            # Применяем градиенты
            self.band[1:-1] += self.lr * gradients[1:-1]

            # Ограничиваем позиции внутри карты
            self.band[:, 0] = np.clip(
                self.band[:, 0], self.cell_size, self.world_w - self.cell_size
            )
            self.band[:, 1] = np.clip(
                self.band[:, 1], self.cell_size, self.world_h - self.cell_size
            )

    def _obstacle_gradient(self, x: float, y: float) -> Tuple[float, float]:
        """Вычисляет градиент отталкивания от препятствий."""
        gc = int(x / self.cell_size)
        gr = int(y / self.cell_size)
        rows, cols = self.obstacle_map.shape

        grad_x, grad_y = 0.0, 0.0
        search_radius = 3

        for dr in range(-search_radius, search_radius + 1):
            for dc in range(-search_radius, search_radius + 1):
                nr, nc = gr + dr, gc + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if self.obstacle_map[nr, nc] >= 1:
                        ox = (nc + 0.5) * self.cell_size
                        oy = (nr + 0.5) * self.cell_size
                        dx = x - ox
                        dy = y - oy
                        dist = math.sqrt(dx**2 + dy**2)
                        safe_dist = self.robot_radius + self.cell_size

                        if dist < safe_dist and dist > 1e-6:
                            # Отталкивающая сила, пропорциональная 1/dist^2
                            force = (safe_dist - dist) / (dist * dist)
                            grad_x += force * dx / dist
                            grad_y += force * dy / dist

        return (grad_x, grad_y)

    def _extract_command(
        self, x: float, y: float, theta: float
    ) -> Tuple[float, float]:
        """Извлекает команду (v, omega) из текущей позы band."""
        # Ищем ближайшую позу
        tolerance = self.cell_size * 1.5
        while self.current_pose_idx < self.num_poses - 1:
            bx, by = self.band[self.current_pose_idx, :2]
            dist = math.sqrt((x - bx)**2 + (y - by)**2)
            if dist < tolerance:
                self.current_pose_idx += 1
            else:
                break

        if self.current_pose_idx >= self.num_poses - 1:
            return (0.0, 0.0)

        # Целевая поза
        target_x = self.band[self.current_pose_idx, 0]
        target_y = self.band[self.current_pose_idx, 1]

        desired_theta = math.atan2(target_y - y, target_x - x)
        angle_diff = (desired_theta - theta + math.pi) % (2 * math.pi) - math.pi

        k_omega = 3.0
        omega = np.clip(k_omega * angle_diff, -self.omega_max, self.omega_max)

        if abs(angle_diff) > math.pi / 4:
            v = 0.1 * self.v_max
        else:
            dist = math.sqrt((x - target_x)**2 + (y - target_y)**2)
            dt_seg = self.time_diffs[
                min(self.current_pose_idx, len(self.time_diffs) - 1)
            ] if self.time_diffs is not None else self.dt
            v = min(self.v_max, dist / max(dt_seg, self.dt))
            v = max(0.1, v)

        return (v, omega)
