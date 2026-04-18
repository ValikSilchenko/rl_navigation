import math

import numpy as np
import networkx as nx

from obstacles import ObstacleManager


class AStarSolver:
    def __init__(self, grid, static_grid, start, goal, obstacle_manager: ObstacleManager):
        self.grid = grid.copy()
        self.static_grid = static_grid
        self.start = start
        self.goal = goal
        self.obstacle_manager = obstacle_manager
        self.graph = self._build_graph()

    def update_grid(self, combined_grid: np.ndarray):
        """Перестраивает граф с учётом новых позиций динамических препятствий."""
        self.grid = combined_grid.copy()
        self.graph = self._build_graph()

    def _build_graph(self):
        G = nx.Graph()
        rows, cols = self.grid.shape

        # Также учитываем зоны опасности вокруг динамических препятствий как повышенный вес
        dynamic_positions = self.obstacle_manager.get_dynamic_positions()
        danger_zone = set()
        for dp in dynamic_positions:
            for di in range(-1, 2):
                for dj in range(-1, 2):
                    ni, nj = dp[0] + di, dp[1] + dj
                    if 0 <= ni < rows and 0 <= nj < cols:
                        danger_zone.add((ni, nj))

        for i in range(rows):
            for j in range(cols):
                if self.grid[i, j] == 0:
                    G.add_node((i, j))

        for i in range(rows):
            for j in range(cols):
                if self.grid[i, j] == 0:
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < rows and 0 <= nj < cols and self.grid[ni, nj] == 0:
                            # Повышенный вес рёбер вблизи динамических препятствий
                            weight = 1.0
                            if (ni, nj) in danger_zone:
                                weight = 3.0
                            G.add_edge((i, j), (ni, nj), weight=weight)

        return G

    def find_path_from(self, start_pos):
        if start_pos not in self.graph or self.goal not in self.graph:
            return []

        try:
            path = nx.astar_path(
                self.graph, start_pos, self.goal,
                heuristic=lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1]),
                weight='weight'
            )
            return path
        except nx.NetworkXNoPath:
            return []


# =============================================================================
# DWA с учётом динамических препятствий
# =============================================================================

class DWASolver:
    def __init__(self, grid, static_grid, start, goal,
                 obstacle_manager: ObstacleManager):
        self.grid = grid.copy()
        self.static_grid = static_grid
        self.start = start
        self.goal = goal
        self.obstacle_manager = obstacle_manager

        self.max_speed = 2.0
        self.max_yaw_rate = 40.0 * math.pi / 180.0
        self.max_accel = 0.2
        self.max_delta_yaw_rate = 40.0 * math.pi / 180.0
        self.v_resolution = 0.1
        self.yaw_rate_resolution = 0.1 * math.pi / 180.0
        self.dt = 0.1
        self.predict_time = 3.0
        self.heading_cost_gain = 0.15
        self.distance_cost_gain = 1.0
        self.speed_cost_gain = 1.0
        self.dynamic_cost_gain = 2.0  # Новый: штраф за близость к динамическим

    def update_grid(self, combined_grid: np.ndarray):
        self.grid = combined_grid.copy()

    def find_path_from(self, start_pos):
        x = [start_pos[1] + 0.5, start_pos[0] + 0.5, 0.0, 0.0, 0.0]
        path = [start_pos]

        for _ in range(100):
            u = self._dwa_control(x)
            x = self._motion(x, u)

            grid_pos = (int(x[1] - 0.5), int(x[0] - 0.5))

            if (0 <= grid_pos[0] < self.grid.shape[0] and
                    0 <= grid_pos[1] < self.grid.shape[1] and
                    self.grid[grid_pos] == 0):

                if grid_pos != path[-1]:
                    last = path[-1]
                    dx = abs(grid_pos[0] - last[0])
                    dy = abs(grid_pos[1] - last[1])
                    if (dx + dy == 1) and (dx == 1 or dy == 1):
                        path.append(grid_pos)
                    else:
                        break

                if grid_pos == self.goal:
                    break
            else:
                break

        return path if len(path) > 1 else []

    def _dwa_control(self, x):
        dw = self._calc_dynamic_window(x)

        best_u = [0.0, 0.0]
        min_cost = float('inf')

        for v in np.arange(dw[0], dw[1], self.v_resolution):
            for w in np.arange(dw[2], dw[3], self.yaw_rate_resolution):
                trajectory = self._predict_trajectory(x, [v, w])

                heading_cost = self._calc_heading_cost(trajectory)
                distance_cost = self._calc_distance_cost(trajectory)
                speed_cost = self._calc_speed_cost([v, w])
                dynamic_cost = self._calc_dynamic_cost(trajectory)

                cost = (heading_cost * self.heading_cost_gain +
                        distance_cost * self.distance_cost_gain +
                        speed_cost * self.speed_cost_gain +
                        dynamic_cost * self.dynamic_cost_gain)

                if cost < min_cost:
                    min_cost = cost
                    best_u = [v, w]

        return best_u

    def _motion(self, x, u):
        x_new = list(x)
        x_new[2] += u[1] * self.dt
        x_new[0] += u[0] * math.cos(x_new[2]) * self.dt
        x_new[1] += u[0] * math.sin(x_new[2]) * self.dt
        x_new[3] = u[0]
        x_new[4] = u[1]
        return x_new

    def _calc_dynamic_window(self, x):
        vs = [self.max_speed * 0.1,
              self.max_speed,
              -self.max_yaw_rate,
              self.max_yaw_rate]

        vd = [x[3] - self.max_accel * self.dt,
              x[3] + self.max_accel * self.dt,
              x[4] - self.max_delta_yaw_rate * self.dt,
              x[4] + self.max_delta_yaw_rate * self.dt]

        dw = [max(vs[0], vd[0]), min(vs[1], vd[1]),
              max(vs[2], vd[2]), min(vs[3], vd[3])]

        return dw

    def _predict_trajectory(self, x_init, u):
        x = list(x_init)
        trajectory = [x[:]]
        time = 0

        while time <= self.predict_time:
            x = self._motion(x, u)
            trajectory.append(x[:])
            time += self.dt

        return np.array(trajectory)

    def _calc_heading_cost(self, trajectory):
        goal_x = self.goal[1] + 0.5
        goal_y = self.goal[0] + 0.5

        dx = goal_x - trajectory[-1, 0]
        dy = goal_y - trajectory[-1, 1]

        goal_theta = math.atan2(dy, dx)
        cost = abs(goal_theta - trajectory[-1, 2])

        return cost

    def _calc_distance_cost(self, trajectory):
        min_dist = float('inf')

        for point in trajectory:
            grid_x = int(point[0] - 0.5)
            grid_y = int(point[1] - 0.5)

            if (0 <= grid_y < self.grid.shape[0] and
                    0 <= grid_x < self.grid.shape[1]):
                if self.grid[grid_y, grid_x] == 1:
                    return float('inf')

            for i in range(self.grid.shape[0]):
                for j in range(self.grid.shape[1]):
                    if self.grid[i, j] == 1:
                        dist = np.sqrt((point[0] - (j + 0.5)) ** 2 +
                                       (point[1] - (i + 0.5)) ** 2)
                        if dist < min_dist:
                            min_dist = dist

        if min_dist < 0.5:
            return float('inf')

        return 1.0 / min_dist if min_dist > 0 else float('inf')

    def _calc_dynamic_cost(self, trajectory):
        """Штраф за близость к предсказанным позициям динамических препятствий."""
        dynamic_obstacles = self.obstacle_manager.get_dynamic_obstacles()
        if not dynamic_obstacles:
            return 0.0

        steps = len(trajectory)
        total_cost = 0.0

        for obs in dynamic_obstacles:
            predicted = obs.predict_positions(steps)
            for t_idx, point in enumerate(trajectory):
                if t_idx < len(predicted):
                    pred_pos = predicted[t_idx]
                    dist = np.sqrt((point[0] - (pred_pos[1] + 0.5)) ** 2 +
                                   (point[1] - (pred_pos[0] + 0.5)) ** 2)
                    if dist < 0.5:
                        return float('inf')
                    elif dist < 2.0:
                        total_cost += 1.0 / dist

        return total_cost

    def _calc_speed_cost(self, u):
        return self.max_speed - u[0]
