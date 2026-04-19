import math
import gymnasium as gym
import numpy as np

import matplotlib.pyplot as plt
from matplotlib import patches

from agent import AgentState
from path_planners import AStarSolver, DWASolver
from obstacles import ObstacleManager
from primitives import Circle


class PathFindingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, world_size: float = 15.0, num_static: int = 8,
                 num_dynamic: int = 4, num_lidar_rays: int = 36,
                 lidar_range: float = 5.0, agent_radius: float = 0.25,
                 dt: float = 0.2, max_episode_time: float = 60.0):
        super().__init__()
        self.world_size = world_size
        self.num_lidar_rays = num_lidar_rays
        self.lidar_range = lidar_range
        self.agent_radius = agent_radius
        self.dt = dt
        self.max_episode_time = max_episode_time

        self.obs_mgr = ObstacleManager(world_size, num_static, num_dynamic)

        # Действия: выбор планировщика (0=A*, 1=DWA, 2=авто)
        self.action_space = gym.spaces.Discrete(3)

        # Наблюдение:
        # lidar (num_lidar_rays) + agent state (5: x, y, theta, v, omega) +
        # goal relative (2: dx, dy) + distance_to_goal (1) +
        # last_algo one-hot (2) + time_remaining (1)
        obs_dim = num_lidar_rays + 5 + 2 + 1 + 2 + 1
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.agent = AgentState(radius=agent_radius)
        self.start = (0.0, 0.0)
        self.goal = (0.0, 0.0)
        self.time_elapsed = 0.0
        self.path_history: list[tuple[float, float]] = []
        self.last_algorithm = -1

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        margin = 1.0
        self.start = (
            np.random.uniform(margin, self.world_size - margin),
            np.random.uniform(margin, self.world_size - margin)
        )
        self.goal = self.start
        while math.sqrt((self.goal[0] - self.start[0]) ** 2 +
                        (self.goal[1] - self.start[1]) ** 2) < self.world_size * 0.3:
            self.goal = (
                np.random.uniform(margin, self.world_size - margin),
                np.random.uniform(margin, self.world_size - margin)
            )

        self.obs_mgr.generate(self.start, self.goal, self.agent_radius)

        self.agent = AgentState(
            x=self.start[0], y=self.start[1],
            theta=math.atan2(self.goal[1] - self.start[1],
                             self.goal[0] - self.start[0]),
            v=0.0, omega=0.0, radius=self.agent_radius
        )
        self.time_elapsed = 0.0
        self.path_history = [(self.agent.x, self.agent.y)]
        self.last_algorithm = -1

        self.astar_solver = AStarSolver(
            self.obs_mgr, self.world_size, resolution=0.5,
            agent_radius=self.agent_radius
        )
        self.dwa_solver = DWASolver(
            self.obs_mgr, self.world_size, self.agent_radius
        )

        return self._get_obs(), {}

    def _get_obs(self):
        # Lidar
        lidar = np.zeros(self.num_lidar_rays, dtype=np.float32)
        for i in range(self.num_lidar_rays):
            angle = self.agent.theta + 2 * math.pi * i / self.num_lidar_rays
            lidar[i] = self.obs_mgr.ray_cast(
                self.agent.x, self.agent.y, angle, self.lidar_range
            ) / self.lidar_range  # нормализация [0, 1]

        # Agent state (нормализованный)
        agent_state = np.array([
            self.agent.x / self.world_size,
            self.agent.y / self.world_size,
            self.agent.theta / (2 * math.pi),
            self.agent.v / self.dwa_solver.max_speed,
            self.agent.omega / self.dwa_solver.max_yaw_rate,
        ], dtype=np.float32)

        # Относительная позиция цели
        dx = (self.goal[0] - self.agent.x) / self.world_size
        dy = (self.goal[1] - self.agent.y) / self.world_size
        dist = math.sqrt((self.goal[0] - self.agent.x) ** 2 +
                         (self.goal[1] - self.agent.y) ** 2) / (self.world_size * math.sqrt(2))

        # Прочее
        last_algo = np.zeros(2, dtype=np.float32)
        if self.last_algorithm >= 0:
            last_algo[self.last_algorithm] = 1.0
        time_remaining = 1.0 - self.time_elapsed / self.max_episode_time

        obs = np.concatenate([
            lidar, agent_state,
            [dx, dy, dist],
            last_algo,
            [time_remaining]
        ])
        return obs.astype(np.float32)

    def step(self, action):
        self.time_elapsed += self.dt

        # Обновляем динамические препятствия
        self.obs_mgr.update_all(self.dt)

        # Выбираем планировщик
        if action == 0:
            v, omega = self._use_astar()
            self.last_algorithm = 0
        elif action == 1:
            v, omega = self._use_dwa()
            self.last_algorithm = 1
        else:
            v_a, w_a = self._use_astar()
            v_d, w_d = self._use_dwa()
            # Выбираем тот, что ведёт ближе к цели
            nx_a = self.agent.x + v_a * math.cos(self.agent.theta + w_a * self.dt) * self.dt
            ny_a = self.agent.y + v_a * math.sin(self.agent.theta + w_a * self.dt) * self.dt
            nx_d = self.agent.x + v_d * math.cos(self.agent.theta + w_d * self.dt) * self.dt
            ny_d = self.agent.y + v_d * math.sin(self.agent.theta + w_d * self.dt) * self.dt
            da = math.sqrt((nx_a - self.goal[0]) ** 2 + (ny_a - self.goal[1]) ** 2)
            dd = math.sqrt((nx_d - self.goal[0]) ** 2 + (ny_d - self.goal[1]) ** 2)
            if da <= dd:
                v, omega = v_a, w_a
                self.last_algorithm = 0
            else:
                v, omega = v_d, w_d
                self.last_algorithm = 1

        # Применяем управление
        self.agent.theta += omega * self.dt
        new_x = self.agent.x + v * math.cos(self.agent.theta) * self.dt
        new_y = self.agent.y + v * math.sin(self.agent.theta) * self.dt
        self.agent.v = v
        self.agent.omega = omega

        # Проверяем коллизию
        collision = False
        if (new_x < 0 or new_x > self.world_size or
                new_y < 0 or new_y > self.world_size):
            collision = True
        elif self.obs_mgr.check_collision(new_x, new_y, self.agent_radius):
            collision = True

        if not collision:
            self.agent.x = new_x
            self.agent.y = new_y
        else:
            # Не двигаемся
            self.agent.v = 0.0

        self.path_history.append((self.agent.x, self.agent.y))

        # Вычисляем награду
        dist_to_goal = math.sqrt((self.agent.x - self.goal[0]) ** 2 +
                                 (self.agent.y - self.goal[1]) ** 2)
        done = False
        reward = 0.0

        goal_threshold = self.agent_radius + 0.3

        if dist_to_goal < goal_threshold:
            reward = 200.0 - self.time_elapsed * 2.0
            done = True
        elif collision:
            reward = -50.0
        else:
            # Прогресс к цели
            if len(self.path_history) >= 2:
                prev = self.path_history[-2]
                prev_dist = math.sqrt((prev[0] - self.goal[0]) ** 2 +
                                      (prev[1] - self.goal[1]) ** 2)
                progress = prev_dist - dist_to_goal
                reward = progress * 10.0  # поощрение за приближение
            reward -= 0.5  # штраф за время

            # Бонус за безопасное расстояние от препятствий
            nearest = self.obs_mgr.get_nearest_distance(self.agent.x, self.agent.y)
            if nearest < self.agent_radius * 3:
                reward -= 0.5

        if self.time_elapsed >= self.max_episode_time:
            reward = -50.0
            done = True

        return self._get_obs(), reward, done, False, {
            "distance_to_goal": dist_to_goal,
            "collision": collision,
            "time": self.time_elapsed,
        }

    def _use_astar(self) -> tuple[float, float]:
        """A* даёт путь → извлекаем следующую точку → pure pursuit."""
        path = self.astar_solver.find_path(
            (self.agent.x, self.agent.y), self.goal)

        if len(path) < 2:
            # Fallback: двигаемся напрямую к цели
            return self._pure_pursuit(self.goal)

        # Находим look-ahead точку
        look_ahead_dist = 1.0
        target = path[1]
        accumulated = 0.0
        for i in range(1, len(path)):
            seg_len = math.sqrt((path[i][0] - path[i - 1][0]) ** 2 +
                                (path[i][1] - path[i - 1][1]) ** 2)
            accumulated += seg_len
            if accumulated >= look_ahead_dist:
                target = path[i]
                break

        return self._pure_pursuit(target)

    def _use_dwa(self) -> tuple[float, float]:
        return self.dwa_solver.compute_velocity(self.agent, self.goal)

    def _pure_pursuit(self, target: tuple[float, float]) -> tuple[float, float]:
        dx = target[0] - self.agent.x
        dy = target[1] - self.agent.y
        angle_to_target = math.atan2(dy, dx)
        angle_diff = angle_to_target - self.agent.theta

        # Нормализуем в [-pi, pi]
        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi

        dist = math.sqrt(dx * dx + dy * dy)
        v = min(self.dwa_solver.max_speed, dist / self.dt)
        omega = np.clip(angle_diff / self.dt,
                        -self.dwa_solver.max_yaw_rate,
                        self.dwa_solver.max_yaw_rate)

        # Замедление при большом угле отклонения
        if abs(angle_diff) > math.radians(45):
            v *= 0.3

        return v, omega

    def render(self, mode='human'):
        fig, ax = plt.subplots(figsize=(12, 12))

        # Фон
        ax.set_facecolor('#f0f0f0')

        # Препятствия
        for obs in self.obs_mgr.obstacles:
            if isinstance(obs.shape, Circle):
                color = 'black' if obs.is_static() else 'orangered'
                alpha = 0.8 if obs.is_static() else 0.6
                circle = plt.Circle((obs.shape.cx, obs.shape.cy),
                                    obs.shape.radius,
                                    color=color, alpha=alpha)
                ax.add_patch(circle)

                if not obs.is_static():
                    # Отрисовка предсказанной траектории
                    pred_pts = []
                    for t in np.arange(0, 3.0, 0.3):
                        pred_pts.append(obs.predict_position(t))
                    if len(pred_pts) > 1:
                        pred_arr = np.array(pred_pts)
                        ax.plot(pred_arr[:, 0], pred_arr[:, 1], linewidth=0.8, alpha=1, color='green')
            else:
                rect_shape = obs.shape
                color = 'dimgray' if obs.is_static() else 'orange'
                alpha = 0.8 if obs.is_static() else 0.6
                from matplotlib.transforms import Affine2D
                rect = patches.Rectangle(
                    (rect_shape.x, rect_shape.y),
                    rect_shape.width, rect_shape.height,
                    linewidth=1, edgecolor='black',
                    facecolor=color, alpha=alpha
                )
                # Поворот
                t = Affine2D().rotate_around(
                    rect_shape.x + rect_shape.width / 2,
                    rect_shape.y + rect_shape.height / 2,
                    rect_shape.angle
                ) + ax.transData
                rect.set_transform(t)
                ax.add_patch(rect)

        # Старт и цель
        ax.scatter(*self.start, c='lime', s=300, marker='o', zorder=10,
                   edgecolors='darkgreen', linewidths=2, label='Start')
        ax.scatter(*self.goal, c='red', s=400, marker='*', zorder=10,
                   edgecolors='darkred', linewidths=2, label='Goal')

        # Путь агента
        if len(self.path_history) > 1:
            path_arr = np.array(self.path_history)
            ax.plot(path_arr[:, 0], path_arr[:, 1], 'b-',
                    linewidth=2, alpha=0.7, label='Path')

        # Агент
        agent_circle = plt.Circle((self.agent.x, self.agent.y),
                                  self.agent_radius, color='blue',
                                  alpha=0.8, zorder=11)
        ax.add_patch(agent_circle)
        # Направление
        arrow_len = self.agent_radius * 2
        ax.arrow(self.agent.x, self.agent.y,
                 arrow_len * math.cos(self.agent.theta),
                 arrow_len * math.sin(self.agent.theta),
                 head_width=0.15, head_length=0.1,
                 fc='cyan', ec='blue', zorder=12)

        # Lidar лучи (опционально)
        for i in range(self.num_lidar_rays):
            angle = self.agent.theta + 2 * math.pi * i / self.num_lidar_rays
            d = self.obs_mgr.ray_cast(self.agent.x, self.agent.y,
                                      angle, self.lidar_range)
            ex = self.agent.x + d * math.cos(angle)
            ey = self.agent.y + d * math.sin(angle)
            color = 'yellow' if d < self.lidar_range else 'lightgray'
            ax.plot([self.agent.x, ex], [self.agent.y, ey],
                    color=color, linewidth=0.5, alpha=0.3)

        ax.set_xlim(-0.5, self.world_size + 0.5)
        ax.set_ylim(-0.5, self.world_size + 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right', fontsize=10)

        dist = math.sqrt((self.agent.x - self.goal[0]) ** 2 +
                         (self.agent.y - self.goal[1]) ** 2)
        ax.set_title(
            f'Continuous 2D Path Finding\n'
            f'Time: {self.time_elapsed:.1f}s | Dist to goal: {dist:.2f} | '
            f'Static obs: {self.obs_mgr.num_static} | '
            f'Dynamic obs: {self.obs_mgr.num_dynamic}',
            fontsize=12
        )

        plt.tight_layout()
        plt.show()
