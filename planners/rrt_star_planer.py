"""
Планировщик RRT* — глобальное планирование в непрерывном пространстве.
Строит дерево случайных деревьев с оптимизацией (rewiring).
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base_planner import BasePlanner


class RRTNode:
    """Узел дерева RRT."""
    __slots__ = ["x", "y", "parent", "cost", "children"]

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.parent: Optional["RRTNode"] = None
        self.cost: float = 0.0
        self.children: List["RRTNode"] = []


class RRTStarPlanner(BasePlanner):
    """
    RRT* планировщик в непрерывном 2D пространстве.
    Строит дерево до цели, затем оптимизирует путь.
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

        # Параметры RRT*
        self.max_iterations = 2000
        self.step_size = self.cell_size * 2.0
        self.goal_tolerance = self.cell_size * 2.0
        self.rewire_radius = self.step_size * 3.0
        self.goal_sample_rate = 0.1

        self.path_world: List[Tuple[float, float]] = []
        self.current_waypoint_idx: int = 0
        self.rng = np.random.default_rng(42)

    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        self.static_map = static_map.copy()
        self.goal = goal
        self.obstacle_map = (static_map >= 1).astype(np.int32)
        rows, cols = self.obstacle_map.shape
        self.world_w = cols * self.cell_size
        self.world_h = rows * self.cell_size
        self.path_world = []
        self.current_waypoint_idx = 0

    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        x, y, theta = current_state["x"], current_state["y"], current_state["theta"]

        if not self.path_world or self.current_waypoint_idx >= len(self.path_world):
            path = self._build_rrt_star(x, y)
            if not path:
                return None
            self.path_world = path
            self.current_waypoint_idx = 0

        return self._follow_path(x, y, theta)

    def _build_rrt_star(
        self, start_x: float, start_y: float
    ) -> List[Tuple[float, float]]:
        """Строит дерево RRT* и извлекает путь."""
        root = RRTNode(start_x, start_y)
        nodes: List[RRTNode] = [root]
        goal_x, goal_y = self.goal
        best_goal_node = None
        best_goal_cost = float("inf")

        for i in range(self.max_iterations):
            # Случайная точка (с bias к цели)
            if self.rng.random() < self.goal_sample_rate:
                rand_x, rand_y = goal_x, goal_y
            else:
                rand_x = self.rng.uniform(0, self.world_w)
                rand_y = self.rng.uniform(0, self.world_h)

            # Ближайший узел
            nearest = min(nodes, key=lambda n: (n.x - rand_x)**2 + (n.y - rand_y)**2)

            # Шаг в направлении случайной точки
            dx = rand_x - nearest.x
            dy = rand_y - nearest.y
            dist = math.sqrt(dx**2 + dy**2)
            if dist < 1e-6:
                continue
            if dist > self.step_size:
                dx = dx / dist * self.step_size
                dy = dy / dist * self.step_size

            new_x = nearest.x + dx
            new_y = nearest.y + dy

            # Проверка коллизий по сегменту
            if not self._collision_free(nearest.x, nearest.y, new_x, new_y):
                continue

            new_node = RRTNode(new_x, new_y)
            new_cost = nearest.cost + math.sqrt(dx**2 + dy**2)

            # Rewiring: ищем лучшего родителя среди соседей
            neighbors = [
                n for n in nodes
                if (n.x - new_x)**2 + (n.y - new_y)**2 < self.rewire_radius**2
            ]

            best_parent = nearest
            best_cost = new_cost

            for n in neighbors:
                nc = n.cost + math.sqrt((n.x - new_x)**2 + (n.y - new_y)**2)
                if nc < best_cost and self._collision_free(n.x, n.y, new_x, new_y):
                    best_parent = n
                    best_cost = nc

            new_node.parent = best_parent
            new_node.cost = best_cost
            best_parent.children.append(new_node)
            nodes.append(new_node)

            # Rewire соседей через новый узел
            for n in neighbors:
                if n == best_parent:
                    continue
                nc = new_node.cost + math.sqrt(
                    (n.x - new_x)**2 + (n.y - new_y)**2
                )
                if nc < n.cost and self._collision_free(new_x, new_y, n.x, n.y):
                    # Перепривязка
                    if n.parent:
                        n.parent.children.remove(n)
                    n.parent = new_node
                    n.cost = nc
                    new_node.children.append(n)

            # Проверяем, достигли ли цели
            dist_to_goal = math.sqrt((new_x - goal_x)**2 + (new_y - goal_y)**2)
            if dist_to_goal < self.goal_tolerance and best_cost < best_goal_cost:
                best_goal_node = new_node
                best_goal_cost = best_cost

        if best_goal_node is None:
            return []

        # Извлечение пути
        path = []
        node = best_goal_node
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        path.reverse()
        path.append(self.goal)

        return path

    def _collision_free(
        self, x1: float, y1: float, x2: float, y2: float
    ) -> bool:
        """Проверяет отсутствие столкновений вдоль отрезка."""
        dist = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
        if dist < 1e-6:
            return self._point_free(x1, y1)

        steps = max(2, int(dist / (self.cell_size * 0.5)))
        for i in range(steps + 1):
            t = i / steps
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            if not self._point_free(px, py):
                return False
        return True

    def _point_free(self, x: float, y: float) -> bool:
        """Проверяет, свободна ли точка."""
        c = int(x / self.cell_size)
        r = int(y / self.cell_size)
        rows, cols = self.obstacle_map.shape
        if r < 0 or r >= rows or c < 0 or c >= cols:
            return False
        # Проверяем окрестность с учётом радиуса робота
        r_cells = max(1, int(self.robot_radius / self.cell_size))
        for dr in range(-r_cells, r_cells + 1):
            for dc in range(-r_cells, r_cells + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    if self.obstacle_map[nr, nc] >= 1:
                        cx = (nc + 0.5) * self.cell_size
                        cy = (nr + 0.5) * self.cell_size
                        d = math.sqrt((x - cx)**2 + (y - cy)**2)
                        if d < self.robot_radius + self.cell_size * 0.3:
                            return False
        return True

    def _follow_path(
        self, x: float, y: float, theta: float
    ) -> Tuple[float, float]:
        """Следование по пути."""
        tolerance = self.cell_size * 1.5
        while self.current_waypoint_idx < len(self.path_world):
            wx, wy = self.path_world[self.current_waypoint_idx]
            dist = math.sqrt((x - wx)**2 + (y - wy)**2)
            if dist < tolerance:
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
            dist = math.sqrt((x - wx)**2 + (y - wy)**2)
            v = min(self.v_max, dist / self.dt)
            v = max(0.1, v)

        return (v, omega)
