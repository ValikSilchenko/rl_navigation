"""
Планировщик DWA (Dynamic Window Approach) — реактивное локальное планирование.
Перебирает допустимые комбинации (v, omega) в динамическом окне,
оценивает траектории и выбирает лучшую.
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np

from .base_planner import BasePlanner


class DWAPlanner(BasePlanner):
    """
    Dynamic Window Approach.
    Реактивный локальный планировщик с учётом кинематических ограничений.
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
        self.accel_max = robot_limits["accel_max"]
        self.alpha_max = robot_limits["alpha_max"]
        self.dt = robot_limits["dt"]
        self.robot_radius = robot_limits["radius"]

        self.obstacle_map = (static_map >= 1).astype(np.int32)

        # Параметры DWA
        self.v_resolution = 0.05        # Разрешение по линейной скорости
        self.omega_resolution = 0.1     # Разрешение по угловой скорости
        self.predict_time = 1.5         # Время прогноза траектории (с)
        self.predict_dt = 0.1           # Шаг прогноза

        # Веса оценочной функции
        self.w_heading = 1.0            # Вес направления к цели
        self.w_clearance = 2.0          # Вес расстояния до препятствий
        self.w_velocity = 0.5           # Вес скорости
        self.w_goal_dist = 3.0          # Вес расстояния до цели

    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        self.static_map = static_map.copy()
        self.goal = goal
        self.obstacle_map = (static_map >= 1).astype(np.int32)

    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        x = current_state["x"]
        y = current_state["y"]
        theta = current_state["theta"]
        v = current_state["v"]
        omega = current_state["omega"]

        # Динамическое окно
        v_min = max(-self.v_max, v - self.accel_max * self.dt)
        v_max = min(self.v_max, v + self.accel_max * self.dt)
        omega_min = max(-self.omega_max, omega - self.alpha_max * self.dt)
        omega_max = min(self.omega_max, omega + self.alpha_max * self.dt)

        best_v, best_omega = 0.0, 0.0
        best_score = -float("inf")

        # Перебор допустимых скоростей
        v_range = np.arange(v_min, v_max + self.v_resolution, self.v_resolution)
        omega_range = np.arange(omega_min, omega_max + self.omega_resolution,
                                self.omega_resolution)

        for cand_v in v_range:
            for cand_omega in omega_range:
                # Симулируем траекторию
                traj = self._simulate_trajectory(
                    x, y, theta, cand_v, cand_omega
                )

                if not traj:
                    continue

                # Оценка траектории
                score = self._evaluate_trajectory(traj, cand_v)

                if score > best_score:
                    best_score = score
                    best_v = cand_v
                    best_omega = cand_omega

        if best_score == -float("inf"):
            # Аварийная остановка
            return (0.0, 0.0)

        return (best_v, best_omega)

    def _simulate_trajectory(
        self,
        x: float, y: float, theta: float,
        v: float, omega: float,
    ) -> list:
        """Симулирует траекторию с заданными (v, omega)."""
        traj = [(x, y, theta)]
        cx, cy, ctheta = x, y, theta

        steps = int(self.predict_time / self.predict_dt)
        for _ in range(steps):
            ctheta += omega * self.predict_dt
            ctheta = (ctheta + math.pi) % (2 * math.pi) - math.pi
            cx += v * math.cos(ctheta) * self.predict_dt
            cy += v * math.sin(ctheta) * self.predict_dt

            # Проверка столкновения
            gc = int(cx / self.cell_size)
            gr = int(cy / self.cell_size)
            rows, cols = self.obstacle_map.shape

            if gc < 0 or gc >= cols or gr < 0 or gr >= rows:
                return []  # За границей
            if self.obstacle_map[gr, gc] >= 1:
                return []  # Столкновение

            # Проверка с учётом радиуса робота
            collision = False
            r_cells = max(1, int(self.robot_radius / self.cell_size))
            for dr in range(-r_cells, r_cells + 1):
                for dc in range(-r_cells, r_cells + 1):
                    nr, nc = gr + dr, gc + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if self.obstacle_map[nr, nc] >= 1:
                            cell_cx = (nc + 0.5) * self.cell_size
                            cell_cy = (nr + 0.5) * self.cell_size
                            d = math.sqrt((cx - cell_cx)**2 + (cy - cell_cy)**2)
                            if d < self.robot_radius + self.cell_size * 0.3:
                                collision = True
                                break
                if collision:
                    break
            if collision:
                return []

            traj.append((cx, cy, ctheta))

        return traj

    def _evaluate_trajectory(self, traj: list, v: float) -> float:
        """Оценивает качество траектории."""
        if not traj:
            return -float("inf")

        end_x, end_y, end_theta = traj[-1]
        gx, gy = self.goal

        # 1. Heading: угол между направлением и целью
        goal_angle = math.atan2(gy - end_y, gx - end_x)
        angle_diff = abs((goal_angle - end_theta + math.pi) % (2 * math.pi) - math.pi)
        heading_score = (math.pi - angle_diff) / math.pi

        # 2. Clearance: минимальное расстояние до препятствий
        min_dist = float("inf")
        rows, cols = self.obstacle_map.shape
        for (tx, ty, _) in traj:
            gc = int(tx / self.cell_size)
            gr = int(ty / self.cell_size)
            for dr in range(-3, 4):
                for dc in range(-3, 4):
                    nr, nc = gr + dr, gc + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        if self.obstacle_map[nr, nc] >= 1:
                            d = math.sqrt(
                                (tx - (nc + 0.5) * self.cell_size)**2 +
                                (ty - (nr + 0.5) * self.cell_size)**2
                            )
                            min_dist = min(min_dist, d)

        clearance_score = min(min_dist, 3.0) / 3.0

        # 3. Velocity
        velocity_score = abs(v) / self.v_max

        # 4. Goal distance
        goal_dist = math.sqrt((end_x - gx)**2 + (end_y - gy)**2)
        start_dist = math.sqrt((traj[0][0] - gx)**2 + (traj[0][1] - gy)**2)
        # Прогресс к цели
        goal_score = max(0, start_dist - goal_dist) / max(start_dist, 0.01)

        score = (
            self.w_heading * heading_score +
            self.w_clearance * clearance_score +
            self.w_velocity * velocity_score +
            self.w_goal_dist * goal_score
        )

        return score
