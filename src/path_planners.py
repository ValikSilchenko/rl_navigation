import math
import heapq
from typing import Optional

import numpy as np

from agent import AgentState
from obstacles import ObstacleManager
from primitives import Circle


class AStarSolver:
    """
    A* на дискретизированной сетке, наложенной на непрерывное пространство.
    Возвращает путь в непрерывных координатах.
    """

    def __init__(self, obstacle_manager: ObstacleManager, world_size: float,
                 resolution: float = 0.5, agent_radius: float = 0.25):
        self.obs_mgr = obstacle_manager
        self.world_size = world_size
        self.resolution = resolution
        self.agent_radius = agent_radius
        self.grid_dim = int(world_size / resolution) + 1

    def find_path(self, start: tuple[float, float],
                  goal: tuple[float, float]) -> list[tuple[float, float]]:
        si, sj = self._to_grid(start)
        gi, gj = self._to_grid(goal)

        if not self._is_free(si, sj) or not self._is_free(gi, gj):
            return []

        open_set = []
        heapq.heappush(open_set, (0.0, si, sj))
        came_from = {}
        g_score = {(si, sj): 0.0}
        closed = set()

        while open_set:
            _, ci, cj = heapq.heappop(open_set)

            if (ci, cj) in closed:
                continue
            closed.add((ci, cj))

            if ci == gi and cj == gj:
                return self._reconstruct(came_from, (gi, gj), start, goal)

            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < self.grid_dim and 0 <= nj < self.grid_dim):
                    continue
                if (ni, nj) in closed:
                    continue
                if not self._is_free(ni, nj):
                    continue

                # Для диагональных — проверяем проходимость
                if abs(di) + abs(dj) == 2:
                    if not self._is_free(ci + di, cj) or not self._is_free(ci, cj + dj):
                        continue
                    step_cost = math.sqrt(2) * self.resolution
                else:
                    step_cost = self.resolution

                # Вес: увеличиваем стоимость вблизи динамических
                wx, wy = self._to_world(ni, nj)
                dyn_penalty = 0.0
                for dobs in self.obs_mgr.get_dynamic_obstacles():
                    dd = dobs.distance_to(wx, wy)
                    if dd < 2.0:
                        dyn_penalty += (2.0 - dd) * 2.0

                tentative_g = g_score[(ci, cj)] + step_cost + dyn_penalty

                if tentative_g < g_score.get((ni, nj), float('inf')):
                    g_score[(ni, nj)] = tentative_g
                    f = tentative_g + self._heuristic(ni, nj, gi, gj)
                    heapq.heappush(open_set, (f, ni, nj))
                    came_from[(ni, nj)] = (ci, cj)

        return []

    def _to_grid(self, pos: tuple[float, float]) -> tuple[int, int]:
        return (int(pos[0] / self.resolution),
                int(pos[1] / self.resolution))

    def _to_world(self, i: int, j: int) -> tuple[float, float]:
        return (i * self.resolution + self.resolution / 2,
                j * self.resolution + self.resolution / 2)

    def _is_free(self, i: int, j: int) -> bool:
        if not (0 <= i < self.grid_dim and 0 <= j < self.grid_dim):
            return False
        wx, wy = self._to_world(i, j)
        return not self.obs_mgr.check_collision(wx, wy, self.agent_radius)

    def _heuristic(self, i1: int, j1: int, i2: int, j2: int) -> float:
        return math.sqrt((i1 - i2) ** 2 + (j1 - j2) ** 2) * self.resolution

    def _reconstruct(self, came_from, end, start, goal):
        path_grid = [end]
        current = end
        while current in came_from:
            current = came_from[current]
            path_grid.append(current)
        path_grid.reverse()

        # Переводим в мировые координаты
        path = [start]
        for node in path_grid[1:-1]:
            path.append(self._to_world(node[0], node[1]))
        path.append(goal)

        return path


class DWASolver:
    """DWA в непрерывном 2D-пространстве."""

    def __init__(self, obstacle_manager: ObstacleManager, world_size: float,
                 agent_radius: float = 0.25):
        self.obs_mgr = obstacle_manager
        self.world_size = world_size
        self.agent_radius = agent_radius

        self.max_speed = 1.5
        self.min_speed = 0.0
        self.max_yaw_rate = math.radians(60)
        self.max_accel = 1.0
        self.max_dyaw = math.radians(80)
        self.v_resolution = 0.05
        self.yaw_resolution = math.radians(2)
        self.dt = 0.1
        self.predict_time = 2.0

        self.heading_gain = 1.0
        self.distance_gain = 1.5
        self.speed_gain = 0.5
        self.dynamic_gain = 2.0

    def compute_velocity(self, state: AgentState,
                         goal: tuple[float, float]) -> tuple[float, float]:
        """Возвращает (v, omega) — управление."""
        dw = self._dynamic_window(state)
        best_v, best_w = 0.0, 0.0
        min_cost = float('inf')

        for v in np.arange(dw[0], dw[1] + 1e-6, self.v_resolution):
            for w in np.arange(dw[2], dw[3] + 1e-6, self.yaw_resolution):
                traj = self._predict(state, v, w)

                heading_c = self._heading_cost(traj, goal)
                dist_c = self._obstacle_cost(traj)
                speed_c = self.max_speed - v
                dyn_c = self._dynamic_cost(traj)

                if dist_c == float('inf') or dyn_c == float('inf'):
                    continue

                cost = (heading_c * self.heading_gain +
                        dist_c * self.distance_gain +
                        speed_c * self.speed_gain +
                        dyn_c * self.dynamic_gain)

                if cost < min_cost:
                    min_cost = cost
                    best_v, best_w = v, w

        return best_v, best_w

    def _dynamic_window(self, s: AgentState):
        return [
            max(self.min_speed, s.v - self.max_accel * self.dt),
            min(self.max_speed, s.v + self.max_accel * self.dt),
            max(-self.max_yaw_rate, s.omega - self.max_dyaw * self.dt),
            min(self.max_yaw_rate, s.omega + self.max_dyaw * self.dt),
        ]

    def _predict(self, state: AgentState, v: float, w: float) -> list[tuple[float, float, float]]:
        x, y, theta = state.x, state.y, state.theta
        traj = [(x, y, theta)]
        t = 0.0
        while t < self.predict_time:
            theta += w * self.dt
            x += v * math.cos(theta) * self.dt
            y += v * math.sin(theta) * self.dt
            traj.append((x, y, theta))
            t += self.dt
        return traj

    def _heading_cost(self, traj, goal):
        x, y, theta = traj[-1]
        angle_to_goal = math.atan2(goal[1] - y, goal[0] - x)
        return abs(angle_to_goal - theta)

    def _obstacle_cost(self, traj):
        min_dist = float('inf')
        for x, y, _ in traj:
            if x < 0 or x > self.world_size or y < 0 or y > self.world_size:
                return float('inf')
            d = self.obs_mgr.get_nearest_distance(x, y)
            if d < self.agent_radius:
                return float('inf')
            min_dist = min(min_dist, d)
        return 1.0 / (min_dist + 1e-6) if min_dist < 3.0 else 0.0

    def _dynamic_cost(self, traj):
        total = 0.0
        dynamic_obs = self.obs_mgr.get_dynamic_obstacles()
        if not dynamic_obs:
            return 0.0

        for idx, (x, y, _) in enumerate(traj):
            t = idx * self.dt
            for dobs in dynamic_obs:
                px, py = dobs.predict_position(t)
                dist = math.sqrt((x - px) ** 2 + (y - py) ** 2)
                effective_r = self.agent_radius
                if isinstance(dobs.shape, Circle):
                    effective_r += dobs.shape.radius
                else:
                    effective_r += max(dobs.shape.width, dobs.shape.height) / 2

                if dist < effective_r:
                    return float('inf')
                elif dist < effective_r + 1.5:
                    total += 1.0 / (dist - effective_r + 0.1)

        return total


class RRTNode:
    """Узел дерева RRT."""
    __slots__ = ['x', 'y', 'parent', 'cost']

    def __init__(self, x: float, y: float, parent: Optional[int] = None, cost: float = 0.0):
        self.x = x
        self.y = y
        self.parent = parent  # индекс родителя в списке nodes
        self.cost = cost      # стоимость пути от корня


class RRTSolver:
    """
    RRT (Rapidly-exploring Random Tree) в непрерывном 2D евклидовом пространстве.

    Особенности:
    - Учёт статических и динамических препятствий при проверке рёбер.
    - Зоны опасности вокруг динамических препятствий (увеличенный радиус проверки).
    - Goal-biased сэмплирование (с вероятностью goal_bias выбираем цель).
    - Постобработка: сглаживание пути (greedy shortcutting).
    """

    def __init__(self, obs_mgr: ObstacleManager, world_size: float,
                 agent_radius: float = 0.25,
                 max_iterations: int = 3000,
                 step_size: float = 0.5,
                 goal_threshold: float = 0.5,
                 goal_bias: float = 0.15,
                 dynamic_safety_margin: float = 0.5,
                 smooth_iterations: int = 150):
        self.obs_mgr = obs_mgr
        self.world_size = world_size
        self.agent_radius = agent_radius
        self.max_iter = max_iterations
        self.step_size = step_size
        self.goal_threshold = goal_threshold
        self.goal_bias = goal_bias
        self.dynamic_safety_margin = dynamic_safety_margin
        self.smooth_iter = smooth_iterations

    def find_path(self, start: tuple[float, float],
                  goal: tuple[float, float]) -> list[tuple[float, float]]:
        """
        Строит RRT от start к goal.
        Возвращает список точек [(x, y), ...] или [] если путь не найден.
        """
        nodes: list[RRTNode] = [RRTNode(start[0], start[1], parent=None, cost=0.0)]

        for iteration in range(self.max_iter):
            # ----- Сэмплирование -----
            if np.random.random() < self.goal_bias:
                sample_x, sample_y = goal
            else:
                sample_x = np.random.uniform(0, self.world_size)
                sample_y = np.random.uniform(0, self.world_size)

            # ----- Поиск ближайшего узла -----
            nearest_idx = self._nearest(nodes, sample_x, sample_y)
            nearest = nodes[nearest_idx]

            # ----- Шаг в сторону сэмпла -----
            dx = sample_x - nearest.x
            dy = sample_y - nearest.y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                continue

            if dist > self.step_size:
                dx = dx / dist * self.step_size
                dy = dy / dist * self.step_size

            new_x = nearest.x + dx
            new_y = nearest.y + dy

            # ----- Проверка границ мира -----
            if new_x < 0 or new_x > self.world_size or new_y < 0 or new_y > self.world_size:
                continue

            # ----- Проверка коллизии ребра -----
            if not self._edge_free(nearest.x, nearest.y, new_x, new_y):
                continue

            # ----- Проверка близости к динамическим препятствиям -----
            if self._in_dynamic_danger(new_x, new_y):
                continue

            # ----- Добавляем узел -----
            step_cost = math.sqrt(dx * dx + dy * dy)
            new_cost = nearest.cost + step_cost
            new_node = RRTNode(new_x, new_y, parent=nearest_idx, cost=new_cost)
            new_idx = len(nodes)
            nodes.append(new_node)

            # ----- Проверяем достижение цели -----
            dist_to_goal = math.sqrt((new_x - goal[0]) ** 2 + (new_y - goal[1]) ** 2)
            if dist_to_goal <= self.goal_threshold:
                # Пробуем подключить напрямую к цели
                if self._edge_free(new_x, new_y, goal[0], goal[1]):
                    goal_cost = new_cost + dist_to_goal
                    goal_node = RRTNode(goal[0], goal[1], parent=new_idx, cost=goal_cost)
                    nodes.append(goal_node)

                    raw_path = self._extract_path(nodes)
                    smoothed = self._smooth_path(raw_path)
                    return smoothed

        # Не нашли путь — пытаемся подключиться к ближайшему к цели узлу
        return self._best_effort_path(nodes, goal)

    def _nearest(self, nodes: list[RRTNode], x: float, y: float) -> int:
        """Находит индекс ближайшего узла."""
        best_idx = 0
        best_dist = float('inf')
        for i, node in enumerate(nodes):
            d = (node.x - x) ** 2 + (node.y - y) ** 2
            if d < best_dist:
                best_dist = d
                best_idx = i
        return best_idx

    def _edge_free(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Проверяет свободность ребра с учётом радиуса агента."""
        return self.obs_mgr.segment_free(x1, y1, x2, y2, self.agent_radius)

    def _in_dynamic_danger(self, x: float, y: float) -> bool:
        """Проверяет, находится ли точка в зоне опасности динамических препятствий."""
        for dyn_obs in self.obs_mgr.get_dynamic_obstacles():
            # Текущая позиция
            d_now = dyn_obs.distance_to(x, y)
            if d_now < self.agent_radius + self.dynamic_safety_margin:
                return True

            # Предсказанные позиции (через 0.5, 1.0, 1.5 секунд)
            for t in [0.5, 1.0, 1.5]:
                px, py = dyn_obs.predict_position(t)
                pred_dist = math.sqrt((x - px) ** 2 + (y - py) ** 2)
                effective_r = self.agent_radius + dyn_obs.get_effective_radius() + self.dynamic_safety_margin * 0.5
                if pred_dist < effective_r:
                    return True

        return False

    def _extract_path(self, nodes: list[RRTNode]) -> list[tuple[float, float]]:
        """Извлекает путь от последнего узла (цель) до корня."""
        path = []
        idx = len(nodes) - 1
        while idx is not None:
            node = nodes[idx]
            path.append((node.x, node.y))
            idx = node.parent
        path.reverse()
        return path

    def _best_effort_path(self, nodes: list[RRTNode],
                          goal: tuple[float, float]) -> list[tuple[float, float]]:
        """Если цель не достигнута, возвращаем путь к ближайшему узлу."""
        if len(nodes) <= 1:
            return []

        best_idx = 0
        best_dist = float('inf')
        for i, node in enumerate(nodes):
            d = math.sqrt((node.x - goal[0]) ** 2 + (node.y - goal[1]) ** 2)
            if d < best_dist:
                best_dist = d
                best_idx = i

        # Извлекаем путь к лучшему узлу
        path = []
        idx = best_idx
        while idx is not None:
            node = nodes[idx]
            path.append((node.x, node.y))
            idx = node.parent
        path.reverse()

        if len(path) > 1:
            return self._smooth_path(path)
        return []

    def _smooth_path(self, path: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Greedy shortcutting: пытаемся соединить несмежные точки напрямую,
        убирая лишние промежуточные.
        """
        if len(path) <= 2:
            return path

        smoothed = list(path)

        for _ in range(self.smooth_iter):
            if len(smoothed) <= 2:
                break

            # Выбираем два случайных индекса
            i = np.random.randint(0, len(smoothed) - 2)
            j = np.random.randint(i + 2, len(smoothed))

            x1, y1 = smoothed[i]
            x2, y2 = smoothed[j]

            # Проверяем, можно ли соединить напрямую
            if self._edge_free(x1, y1, x2, y2):
                # Проверяем что прямой путь не проходит через зону динамических опасностей
                mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
                if not self._in_dynamic_danger(mid_x, mid_y):
                    # Удаляем промежуточные точки
                    smoothed = smoothed[:i + 1] + smoothed[j:]

        return smoothed

    def get_tree_edges(self, start: tuple[float, float],
                       goal: tuple[float, float]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """
        Для визуализации: строит дерево и возвращает список рёбер.
        (Использовать только при рендеринге, т.к. строит дерево заново.)
        """
        nodes = [RRTNode(start[0], start[1])]
        edges = []

        for _ in range(min(self.max_iter, 500)):  # ограничиваем для визуализации
            if np.random.random() < self.goal_bias:
                sx, sy = goal
            else:
                sx = np.random.uniform(0, self.world_size)
                sy = np.random.uniform(0, self.world_size)

            ni = self._nearest(nodes, sx, sy)
            n = nodes[ni]
            dx, dy = sx - n.x, sy - n.y
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                continue
            if dist > self.step_size:
                dx, dy = dx / dist * self.step_size, dy / dist * self.step_size
            nx_, ny_ = n.x + dx, n.y + dy
            if 0 <= nx_ <= self.world_size and 0 <= ny_ <= self.world_size:
                if self._edge_free(n.x, n.y, nx_, ny_):
                    nodes.append(RRTNode(nx_, ny_, ni))
                    edges.append(((n.x, n.y), (nx_, ny_)))
                    if math.sqrt((nx_ - goal[0]) ** 2 + (ny_ - goal[1]) ** 2) < self.goal_threshold:
                        break

        return edges

