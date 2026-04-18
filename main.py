import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
import networkx as nx

from stable_baselines3 import PPO


class PathFindingEnv(gym.Env):
    def __init__(self, grid_size=20, obstacle_ratio=0.3):
        super(PathFindingEnv, self).__init__()
        self.grid_size = grid_size
        self.obstacle_ratio = obstacle_ratio

        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(
            low=0, high=1,
            shape=(grid_size * grid_size + 4 + 3,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.grid = np.zeros((self.grid_size, self.grid_size))
        num_obstacles = int(self.grid_size * self.grid_size * self.obstacle_ratio)

        obstacle_positions = set()
        while len(obstacle_positions) < num_obstacles:
            x, y = np.random.randint(0, self.grid_size, 2)
            obstacle_positions.add((x, y))

        self.start = None
        self.goal = None

        while self.start is None or self.start in obstacle_positions:
            self.start = (np.random.randint(0, self.grid_size),
                          np.random.randint(0, self.grid_size))

        while self.goal is None or self.goal in obstacle_positions or self.goal == self.start:
            self.goal = (np.random.randint(0, self.grid_size),
                         np.random.randint(0, self.grid_size))

        for pos in obstacle_positions:
            self.grid[pos] = 1

        self.current_pos = self.start
        self.steps = 0
        self.max_steps = self.grid_size * self.grid_size * 2
        self.visited = set()
        self.visited.add(self.current_pos)
        self.path = [self.current_pos]
        self.last_algorithm = -1

        self.astar_solver = AStarSolver(self.grid, self.start, self.goal)
        self.dwa_solver = DWASolver(self.grid, self.start, self.goal)

        return self._get_obs(), {}

    def _get_obs(self):
        grid_flat = self.grid.flatten()
        current_pos_norm = np.array(self.current_pos) / self.grid_size
        goal_pos_norm = np.array(self.goal) / self.grid_size
        steps_norm = self.steps / self.max_steps
        last_algo_one_hot = np.zeros(2)
        if self.last_algorithm >= 0:
            last_algo_one_hot[self.last_algorithm] = 1

        obs = np.concatenate([
            grid_flat,
            current_pos_norm,
            goal_pos_norm,
            [steps_norm],
            last_algo_one_hot
        ])

        return obs.astype(np.float32)

    def step(self, action):
        self.steps += 1

        if action == 0:
            next_path = self.astar_solver.find_path_from(self.current_pos)
            self.last_algorithm = 0
        elif action == 1:
            next_path = self.dwa_solver.find_path_from(self.current_pos)
            self.last_algorithm = 1
        else:
            optimal_astar = self.astar_solver.find_path_from(self.current_pos)
            optimal_dwa = self.dwa_solver.find_path_from(self.current_pos)

            if optimal_astar and optimal_dwa:
                if len(optimal_astar) <= len(optimal_dwa):
                    next_path = optimal_astar
                    self.last_algorithm = 0
                else:
                    next_path = optimal_dwa
                    self.last_algorithm = 1
            elif optimal_astar:
                next_path = optimal_astar
                self.last_algorithm = 0
            elif optimal_dwa:
                next_path = optimal_dwa
                self.last_algorithm = 1
            else:
                next_path = []

        done = False

        if next_path and len(next_path) > 1:
            self.current_pos = next_path[1]
            self.path.append(self.current_pos)
            self.visited.add(self.current_pos)

            distance_to_goal = np.linalg.norm(np.array(self.current_pos) - np.array(self.goal))
            reward = -0.01 - distance_to_goal * 0.001

            if self.current_pos == self.goal:
                reward = 100 - self.steps * 0.1
                done = True
        else:
            reward = -1

        if self.steps >= self.max_steps:
            reward = -50
            done = True

        truncated = False
        return self._get_obs(), reward, done, truncated, {}

    def render(self, mode='human'):
        fig, ax = plt.subplots(figsize=(10, 10))

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.grid[i, j] == 1:
                    rect = patches.Rectangle((j, i), 1, 1, linewidth=1,
                                             edgecolor='black', facecolor='black')
                    ax.add_patch(rect)
                else:
                    rect = patches.Rectangle((j, i), 1, 1, linewidth=1,
                                             edgecolor='gray', facecolor='white')
                    ax.add_patch(rect)

        ax.scatter(self.start[1] + 0.5, self.start[0] + 0.5,
                   c='green', s=200, marker='o', label='Start')
        ax.scatter(self.goal[1] + 0.5, self.goal[0] + 0.5,
                   c='red', s=200, marker='*', label='Goal')

        if len(self.path) > 1:
            path_array = np.array(self.path)
            ax.plot(path_array[:, 1] + 0.5, path_array[:, 0] + 0.5,
                    'b-', linewidth=2, label='Path')

        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.legend()
        ax.set_title(f'Path Finding Environment (Steps: {self.steps})')
        plt.show()


class AStarSolver:
    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal
        self.graph = self._build_graph()

    def _build_graph(self):
        G = nx.Graph()
        rows, cols = self.grid.shape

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
                            weight = 1  # ортогональный шаг имеет вес 1
                            G.add_edge((i, j), (ni, nj), weight=weight)

        return G

    def find_path_from(self, start_pos):
        if start_pos not in self.graph or self.goal not in self.graph:
            return []

        try:
            path = nx.astar_path(self.graph, start_pos, self.goal,
                                 heuristic=lambda a, b: np.linalg.norm(np.array(a) - np.array(b)))
            return path
        except nx.NetworkXNoPath:
            return []


class DWASolver:
    def __init__(self, grid, start, goal):
        self.grid = grid
        self.start = start
        self.goal = goal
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
                    # Разрешаем только ортогональные шаги
                    if (dx + dy == 1) and (dx == 1 or dy == 1):
                        path.append(grid_pos)
                    else:
                        # Недопустимый диагональный шаг – прерываем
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

                cost = (heading_cost * self.heading_cost_gain +
                        distance_cost * self.distance_cost_gain +
                        speed_cost * self.speed_cost_gain)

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

    def _calc_speed_cost(self, u):
        return self.max_speed - u[0]


def train_model():
    env = PathFindingEnv()

    model = PPO("MlpPolicy", env, verbose=1)

    model.learn(total_timesteps=50000)

    return model


def test_model(model):
    env = PathFindingEnv()
    obs, _ = env.reset()

    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)

    print(f"Episode finished in {env.steps} steps")
    print(f"Final position: {env.current_pos}, Goal: {env.goal}")
    print(f"Success: {env.current_pos == env.goal}")

    env.render()

    return env


if __name__ == "__main__":
    model = train_model()
    test_env = test_model(model)