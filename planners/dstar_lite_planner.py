"""
Планировщик D* Lite — глобальное планирование с учётом динамических изменений карты.
Реализует упрощённую версию D* Lite на дискретной сетке.
"""

import heapq
import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_planner import BasePlanner


class DStarLitePlanner(BasePlanner):
    """
    D* Lite планировщик.
    В отличие от A*, пересчитывает путь инкрементально при обнаружении
    изменений в карте. При каждом вызове plan() обновляет карту
    по локальной сетке из наблюдения и корректирует путь.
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

        self.obstacle_map = (static_map >= 1).astype(np.int32)
        self.known_map = self.obstacle_map.copy()
        self.rows, self.cols = self.obstacle_map.shape

        self.path: List[Tuple[int, int]] = []
        self.path_world: List[Tuple[float, float]] = []
        self.current_waypoint_idx: int = 0

        # D* Lite state
        self.km = 0  # key modifier
        self.rhs = {}
        self.g = {}
        self.open_list = []
        self.start = None
        self.goal_cell = None
        self._initialized = False

    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        self.static_map = static_map.copy()
        self.goal = goal
        self.obstacle_map = (static_map >= 1).astype(np.int32)
        self.known_map = self.obstacle_map.copy()
        self.rows, self.cols = self.obstacle_map.shape
        self.path = []
        self.path_world = []
        self.current_waypoint_idx = 0
        self._initialized = False

    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        x, y, theta = current_state["x"], current_state["y"], current_state["theta"]
        gx, gy = self.goal

        start_c = np.clip(int(x / self.cell_size), 0, self.cols - 1)
        start_r = np.clip(int(y / self.cell_size), 0, self.rows - 1)
        goal_c = np.clip(int(gx / self.cell_size), 0, self.cols - 1)
        goal_r = np.clip(int(gy / self.cell_size), 0, self.rows - 1)

        start = (start_r, start_c)
        goal = (goal_r, goal_c)

        if not self._initialized or goal != self.goal_cell:
            self._initialize(start, goal)
            self._compute_shortest_path()
            self._extract_path(start)
            self._initialized = True

        # Проверяем, нужно ли перепланировать
        changed = self._detect_changes(start)
        if changed:
            self._update_and_replan(start, changed)
            self._extract_path(start)

        if not self.path_world or self.current_waypoint_idx >= len(self.path_world):
            # Запасной вариант — полный пересчёт
            self._initialized = False
            return self._simple_move_to_goal(x, y, theta)

        return self._follow_path(x, y, theta)

    def _initialize(self, start: Tuple[int, int], goal: Tuple[int, int]):
        """Инициализация D* Lite."""
        self.start = start
        self.goal_cell = goal
        self.km = 0
        self.rhs = {}
        self.g = {}
        self.open_list = []

        for r in range(self.rows):
            for c in range(self.cols):
                self.g[(r, c)] = float("inf")
                self.rhs[(r, c)] = float("inf")

        self.rhs[self.goal_cell] = 0
        h = self._heuristic(self.start, self.goal_cell)
        heapq.heappush(self.open_list, (h, 0, self.goal_cell))

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _calculate_key(self, s: Tuple[int, int]) -> Tuple[float, float]:
        g_val = self.g.get(s, float("inf"))
        rhs_val = self.rhs.get(s, float("inf"))
        min_val = min(g_val, rhs_val)
        return (min_val + self._heuristic(self.start, s) + self.km, min_val)

    def _get_neighbors(self, s: Tuple[int, int]) -> List[Tuple[Tuple[int, int], float]]:
        """Возвращает соседей с стоимостью перехода."""
        neighbors = []
        for dr, dc, cost in [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
                              (-1, -1, 1.414), (-1, 1, 1.414),
                              (1, -1, 1.414), (1, 1, 1.414)]:
            nr, nc = s[0] + dr, s[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                if self.known_map[nr, nc] == 0:
                    neighbors.append(((nr, nc), cost))
        return neighbors

    def _compute_shortest_path(self):
        """Основной цикл D* Lite."""
        iterations = 0
        max_iter = self.rows * self.cols * 2

        while iterations < max_iter and self.open_list:
            k_old = self.open_list[0][:2]
            k_start = self._calculate_key(self.start)

            if not (k_old < k_start or
                    self.rhs.get(self.start, float("inf")) !=
                    self.g.get(self.start, float("inf"))):
                break

            _, _, u = heapq.heappop(self.open_list)
            k_new = self._calculate_key(u)

            if k_old < k_new:
                heapq.heappush(self.open_list, (*k_new, u))
            elif self.g.get(u, float("inf")) > self.rhs.get(u, float("inf")):
                self.g[u] = self.rhs[u]
                for (s, c) in self._get_neighbors(u):
                    self._update_vertex(s)
            else:
                self.g[u] = float("inf")
                self._update_vertex(u)
                for (s, c) in self._get_neighbors(u):
                    self._update_vertex(s)

            iterations += 1

    def _update_vertex(self, s: Tuple[int, int]):
        if s != self.goal_cell:
            min_rhs = float("inf")
            for (n, c) in self._get_neighbors(s):
                val = self.g.get(n, float("inf")) + c
                if val < min_rhs:
                    min_rhs = val
            self.rhs[s] = min_rhs

        # Удаляем из open_list (ленивое удаление)
        if self.g.get(s, float("inf")) != self.rhs.get(s, float("inf")):
            k = self._calculate_key(s)
            heapq.heappush(self.open_list, (*k, s))

    def _detect_changes(
        self, start: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        """Обнаруживает изменения в карте вокруг робота (упрощённо)."""
        changed = []
        # Сравниваем known_map с obstacle_map в окрестности робота
        radius = 5
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r, c = start[0] + dr, start[1] + dc
                if 0 <= r < self.rows and 0 <= c < self.cols:
                    if self.known_map[r, c] != self.obstacle_map[r, c]:
                        self.known_map[r, c] = self.obstacle_map[r, c]
                        changed.append((r, c))
        return changed

    def _update_and_replan(
        self,
        start: Tuple[int, int],
        changed_cells: List[Tuple[int, int]],
    ):
        """Инкрементальное обновление при изменениях."""
        old_start = self.start
        self.start = start
        self.km += self._heuristic(old_start, start)

        for cell in changed_cells:
            self._update_vertex(cell)
            for (n, c) in self._get_neighbors(cell):
                self._update_vertex(n)

        self._compute_shortest_path()

    def _extract_path(self, start: Tuple[int, int]):
        """Извлекает путь от start до goal."""
        self.path = []
        self.path_world = []
        self.current_waypoint_idx = 0

        current = start
        max_steps = self.rows * self.cols
        visited = set()

        for _ in range(max_steps):
            if current == self.goal_cell:
                self.path.append(current)
                break
            if current in visited:
                break
            visited.add(current)
            self.path.append(current)

            # Выбираем соседа с минимальным g + cost
            best = None
            best_cost = float("inf")
            for (n, c) in self._get_neighbors(current):
                val = self.g.get(n, float("inf")) + c
                if val < best_cost:
                    best_cost = val
                    best = n
            if best is None:
                break
            current = best

        self.path_world = [
            ((c + 0.5) * self.cell_size, (r + 0.5) * self.cell_size)
            for r, c in self.path
        ]

    def _follow_path(
        self, x: float, y: float, theta: float
    ) -> Tuple[float, float]:
        """Следование по пути (аналогично A*)."""
        while self.current_waypoint_idx < len(self.path_world):
            wx, wy = self.path_world[self.current_waypoint_idx]
            dist = math.sqrt((x - wx) ** 2 + (y - wy) ** 2)
            if dist < self.cell_size * 1.0:
                self.current_waypoint_idx += 1
            else:
                break

        if self.current_waypoint_idx >= len(self.path_world):
            return (0.0, 0.0)

        wx, wy = self.path_world[self.current_waypoint_idx]
        desired_theta = math.atan2(wy - y, wx - x)
        angle_diff = (desired_theta - theta + math.pi) % (2 * math.pi) - math.pi

        k_omega = 3.0
        omega = np.clip(k_omega * angle_diff, -self.omega_max, self.omega_max)

        if abs(angle_diff) > math.pi / 4:
            v = 0.1 * self.v_max
        else:
            dist = math.sqrt((x - wx) ** 2 + (y - wy) ** 2)
            v = min(self.v_max, dist / self.dt)
            v = max(0.1, v)

        return (v, omega)

    def _simple_move_to_goal(
        self, x: float, y: float, theta: float
    ) -> Tuple[float, float]:
        """Простое движение к цели как запасной вариант."""
        gx, gy = self.goal
        desired_theta = math.atan2(gy - y, gx - x)
        angle_diff = (desired_theta - theta + math.pi) % (2 * math.pi) - math.pi

        omega = np.clip(3.0 * angle_diff, -self.omega_max, self.omega_max)
        v = self.v_max * 0.5 if abs(angle_diff) < math.pi / 3 else 0.1

        return (v, omega)
