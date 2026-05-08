"""
Планировщик A* — глобальное планирование на сетке.
Находит кратчайший путь на дискретной сетке, затем генерирует команды
для следования по нему.
"""

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_planner import BasePlanner


class AStarPlanner(BasePlanner):
    """
    A* планировщик на дискретной сетке.
    Строит глобальный путь от текущей позиции до цели,
    затем выдаёт (v, omega) для следования по waypoints.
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
        self.path: List[Tuple[int, int]] = []
        self.path_world: List[Tuple[float, float]] = []
        self.current_waypoint_idx: int = 0

        # Создаём бинарную карту проходимости
        self.obstacle_map = (static_map >= 1).astype(np.int32)

    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        self.static_map = static_map.copy()
        self.goal = goal
        self.obstacle_map = (static_map >= 1).astype(np.int32)
        self.path = []
        self.path_world = []
        self.current_waypoint_idx = 0

    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        x, y, theta = current_state["x"], current_state["y"], current_state["theta"]
        gx, gy = self.goal

        # Координаты в сетке
        start_c = int(x / self.cell_size)
        start_r = int(y / self.cell_size)
        goal_c = int(gx / self.cell_size)
        goal_r = int(gy / self.cell_size)

        rows, cols = self.obstacle_map.shape

        # Клипирование
        start_r = np.clip(start_r, 0, rows - 1)
        start_c = np.clip(start_c, 0, cols - 1)
        goal_r = np.clip(goal_r, 0, rows - 1)
        goal_c = np.clip(goal_c, 0, cols - 1)

        # Перестроим путь, если его нет или мы далеко от текущего waypoint
        if not self.path_world or self.current_waypoint_idx >= len(self.path_world):
            self.path = self._astar(
                (start_r, start_c), (goal_r, goal_c)
            )
            if not self.path:
                return None
            self.path_world = [
                ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)
                for r, c in self.path
            ]
            self.current_waypoint_idx = 0

        # Следование по пути
        return self._follow_path(x, y, theta)

    def _follow_path(
        self, x: float, y: float, theta: float
    ) -> Tuple[float, float]:
        """Генерирует команду (v, omega) для следования к текущему waypoint."""
        # Пропускаем достигнутые waypoints
        while self.current_waypoint_idx < len(self.path_world):
            wx, wy = self.path_world[self.current_waypoint_idx]
            dist = math.sqrt((x - wx) ** 2 + (y - wy) ** 2)
            if dist < self.cell_size * 1.0:
                self.current_waypoint_idx += 1
            else:
                break

        if self.current_waypoint_idx >= len(self.path_world):
            # Цель достигнута по пути
            return (0.0, 0.0)

        wx, wy = self.path_world[self.current_waypoint_idx]

        # Вычисляем желаемый угол
        desired_theta = math.atan2(wy - y, wx - x)
        angle_diff = desired_theta - theta
        # Нормализация
        angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi

        # Пропорциональное управление
        k_omega = 3.0
        omega = np.clip(k_omega * angle_diff, -self.omega_max, self.omega_max)

        # Скорость зависит от угловой ошибки
        if abs(angle_diff) > math.pi / 4:
            v = 0.1 * self.v_max  # Сначала поворачиваемся
        else:
            dist = math.sqrt((x - wx) ** 2 + (y - wy) ** 2)
            v = min(self.v_max, dist / self.dt)
            v = max(0.1, v)

        return (v, omega)

    def _astar(
        self,
        start: Tuple[int, int],
        goal: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """
        A* поиск на сетке.

        Returns:
            Список ячеек (row, col) от start до goal, или пустой список.
        """
        rows, cols = self.obstacle_map.shape

        # Если начало или цель в стене, ищем ближайшую свободную
        if self.obstacle_map[start[0], start[1]] >= 1:
            start = self._find_nearest_free(start)
            if start is None:
                return []
        if self.obstacle_map[goal[0], goal[1]] >= 1:
            goal = self._find_nearest_free(goal)
            if goal is None:
                return []

        def heuristic(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_set = []
        heapq.heappush(open_set, (0 + heuristic(start, goal), 0, start))
        came_from = {}
        g_score = {start: 0}

        # 8-связность
        neighbors = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1)
        ]
        costs = [1, 1, 1, 1, 1.414, 1.414, 1.414, 1.414]

        while open_set:
            f, _, current = heapq.heappop(open_set)

            if current == goal:
                # Восстанавливаем путь
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                path.reverse()
                return path

            for (dr, dc), cost in zip(neighbors, costs):
                nr, nc = current[0] + dr, current[1] + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if self.obstacle_map[nr, nc] >= 1:
                        continue
                    # Для диагональных — проверяем, что оба смежных свободны
                    if abs(dr) + abs(dc) == 2:
                        if (self.obstacle_map[current[0] + dr, current[1]] >= 1 or
                                self.obstacle_map[current[0], current[1] + dc] >= 1):
                            continue

                    tentative_g = g_score[current] + cost
                    neighbor = (nr, nc)
                    if tentative_g < g_score.get(neighbor, float("inf")):
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        f_score = tentative_g + heuristic(neighbor, goal)
                        heapq.heappush(
                            open_set, (f_score, tentative_g, neighbor)
                        )

        return []  # Путь не найден

    def _find_nearest_free(
        self, pos: Tuple[int, int]
    ) -> Optional[Tuple[int, int]]:
        """Находит ближайшую свободную ячейку."""
        rows, cols = self.obstacle_map.shape
        from collections import deque
        queue = deque([pos])
        visited = {pos}
        while queue:
            r, c = queue.popleft()
            if self.obstacle_map[r, c] == 0:
                return (r, c)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols
                        and (nr, nc) not in visited):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return None
