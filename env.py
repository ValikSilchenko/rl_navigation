import gymnasium as gym
import numpy as np

import matplotlib.pyplot as plt
from matplotlib import patches

from path_planners import AStarSolver, DWASolver
from obstacles import MovementPattern, ObstacleManager


class PathFindingEnv(gym.Env):
    def __init__(self, grid_size=20, static_obstacle_ratio=0.2, dynamic_obstacle_count=5):
        super(PathFindingEnv, self).__init__()
        self.grid_size = grid_size
        self.static_obstacle_ratio = static_obstacle_ratio
        self.dynamic_obstacle_count = dynamic_obstacle_count

        # 3 действия: A*, DWA, авто-выбор
        self.action_space = gym.spaces.Discrete(3)

        # Наблюдение: статическая сетка + динамическая сетка +
        # позиция агента (2) + цель (2) + шаг (1) + last_algo one-hot (2)
        obs_size = grid_size * grid_size * 2 + 4 + 3
        self.observation_space = gym.spaces.Box(
            low=0, high=1,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.obstacle_manager = ObstacleManager(
            grid_size, static_obstacle_ratio, dynamic_obstacle_count
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Выбираем start и goal
        self.start = (np.random.randint(0, self.grid_size),
                      np.random.randint(0, self.grid_size))
        self.goal = self.start
        while self.goal == self.start:
            self.goal = (np.random.randint(0, self.grid_size),
                         np.random.randint(0, self.grid_size))

        forbidden = {self.start, self.goal}

        # Генерируем препятствия
        self.static_grid = self.obstacle_manager.generate(forbidden)

        self.current_pos = self.start
        self.steps = 0
        self.max_steps = self.grid_size * self.grid_size * 2
        self.visited = {self.current_pos}
        self.path = [self.current_pos]
        self.last_algorithm = -1

        # Создаём планировщики с учётом текущей комбинированной сетки
        combined = self.obstacle_manager.get_combined_grid(self.static_grid)
        self.astar_solver = AStarSolver(combined, self.static_grid,
                                        self.start, self.goal,
                                        self.obstacle_manager)
        self.dwa_solver = DWASolver(combined, self.static_grid,
                                    self.start, self.goal,
                                    self.obstacle_manager)

        return self._get_obs(), {}

    def _get_obs(self):
        static_flat = self.static_grid.flatten()
        dynamic_flat = self.obstacle_manager.get_dynamic_grid().flatten()
        current_pos_norm = np.array(self.current_pos) / self.grid_size
        goal_pos_norm = np.array(self.goal) / self.grid_size
        steps_norm = self.steps / self.max_steps
        last_algo_one_hot = np.zeros(2)
        if self.last_algorithm >= 0:
            last_algo_one_hot[self.last_algorithm] = 1

        obs = np.concatenate([
            static_flat,
            dynamic_flat,
            current_pos_norm,
            goal_pos_norm,
            [steps_norm],
            last_algo_one_hot
        ])

        return obs.astype(np.float32)

    def step(self, action):
        self.steps += 1

        # Обновляем динамические препятствия
        self.obstacle_manager.update_all(
            self.static_grid,
            {self.current_pos, self.goal}
        )

        # Получаем актуальную комбинированную сетку
        combined = self.obstacle_manager.get_combined_grid(self.static_grid)

        # Обновляем сетки в планировщиках
        self.astar_solver.update_grid(combined)
        self.dwa_solver.update_grid(combined)

        # Проверяем, не наехало ли динамическое препятствие на агента
        if combined[self.current_pos] == 1:
            # Агент столкнулся с динамическим препятствием — штраф, но не конец
            reward = -5.0
            return self._get_obs(), reward, False, False, {}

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
            next_cell = next_path[1]

            # Проверяем, свободна ли следующая клетка
            if (0 <= next_cell[0] < self.grid_size and
                    0 <= next_cell[1] < self.grid_size and
                    combined[next_cell] == 0):
                self.current_pos = next_cell
                self.path.append(self.current_pos)
                self.visited.add(self.current_pos)

                distance_to_goal = np.linalg.norm(
                    np.array(self.current_pos) - np.array(self.goal))
                reward = -0.01 - distance_to_goal * 0.001

                if self.current_pos == self.goal:
                    reward = 100 - self.steps * 0.1
                    done = True
            else:
                # Следующая клетка заблокирована (динамическое препятствие)
                reward = -0.5
        else:
            reward = -1

        if self.steps >= self.max_steps:
            reward = -50
            done = True

        truncated = False
        return self._get_obs(), reward, done, truncated, {}

    def render(self, mode='human'):
        fig, ax = plt.subplots(figsize=(10, 10))

        combined = self.obstacle_manager.get_combined_grid(self.static_grid)
        dynamic_positions = self.obstacle_manager.get_dynamic_positions()

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if self.static_grid[i, j] == 1:
                    rect = patches.Rectangle((j, i), 1, 1, linewidth=1,
                                             edgecolor='black', facecolor='black')
                    ax.add_patch(rect)
                elif (i, j) in dynamic_positions:
                    rect = patches.Rectangle((j, i), 1, 1, linewidth=1,
                                             edgecolor='darkred', facecolor='orange',
                                             alpha=0.8)
                    ax.add_patch(rect)
                else:
                    rect = patches.Rectangle((j, i), 1, 1, linewidth=1,
                                             edgecolor='gray', facecolor='white')
                    ax.add_patch(rect)

        # Отрисовка маршрутов патрулирования
        for obs in self.obstacle_manager.get_dynamic_obstacles():
            if obs.pattern == MovementPattern.PATROL and len(obs.patrol_points) > 1:
                pts = np.array(obs.patrol_points)
                ax.plot(pts[:, 1] + 0.5, pts[:, 0] + 0.5,
                        'r--', linewidth=1, alpha=0.3)

        ax.scatter(self.start[1] + 0.5, self.start[0] + 0.5,
                   c='green', s=200, marker='o', label='Start', zorder=5)
        ax.scatter(self.goal[1] + 0.5, self.goal[0] + 0.5,
                   c='red', s=200, marker='*', label='Goal', zorder=5)

        if len(self.path) > 1:
            path_array = np.array(self.path)
            ax.plot(path_array[:, 1] + 0.5, path_array[:, 0] + 0.5,
                    'b-', linewidth=2, label='Path', zorder=4)

        # Текущая позиция агента
        ax.scatter(self.current_pos[1] + 0.5, self.current_pos[0] + 0.5,
                   c='blue', s=150, marker='D', label='Agent', zorder=6)

        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.legend(loc='upper right')
        ax.set_title(f'Path Finding Environment (Steps: {self.steps})\n'
                     f'Black=Static, Orange=Dynamic obstacles')
        plt.tight_layout()
        plt.show()
