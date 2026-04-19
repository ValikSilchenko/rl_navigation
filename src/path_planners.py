import math
import heapq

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
