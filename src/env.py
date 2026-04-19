import logging
import math
import gymnasium as gym
import numpy as np

import matplotlib.pyplot as plt
from matplotlib import patches

from agent import AgentState
from path_planners import AStarSolver, DWASolver, RRTSolver
from obstacles import ObstacleManager
from primitives import Circle

logger = logging.getLogger(__name__)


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

        # действия: A*, DWA, RRT, авто-выбор
        self.action_space = gym.spaces.Discrete(4)
        self.agent = AgentState(radius=agent_radius)

        # sensors + agent params(5) + goal point(2) + path to dist(1) + algorithms(3) + time(1)
        obs_dim = num_lidar_rays + self.agent.obs_params_count + 2 + 1 + 3 + 1
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        self.start = (0.0, 0.0)
        self.goal = (0.0, 0.0)
        self.time_elapsed = 0.0
        self.path_history: list[tuple[float, float]] = []
        self.last_algorithm = -1
        self.rrt_cached_path: list[tuple[float, float]] = []
        self.rrt_path_index = 0

    def reset(self, seed=None, options=None):
        logger.debug("Reset env")
        super().reset(seed=seed)

        free_cells, maze_gen = self.obs_mgr.generate_maze(self.agent_radius)

        self.start, self.goal = maze_gen.pick_start_goal(free_cells)

        logger.debug("Checking points on reset")
        while self.obs_mgr.check_collision(self.start[0], self.start[1], self.agent_radius) or \
                self.obs_mgr.check_collision(self.goal[0], self.goal[1], self.agent_radius):
            self.start, self.goal = maze_gen.pick_start_goal(free_cells)
        logger.debug("Points are checked")

        self.agent = AgentState(
            x=self.start[0], y=self.start[1],
            theta=math.atan2(self.goal[1] - self.start[1],
                             self.goal[0] - self.start[0]),
            radius=self.agent_radius
        )
        self.time_elapsed = 0.0
        self.path_history = [(self.agent.x, self.agent.y)]
        self.last_algorithm = -1
        self.rrt_cached_path = []
        self.rrt_path_index = 0

        self.astar_solver = AStarSolver(self.obs_mgr, self.world_size,
                                        resolution=0.3,
                                        agent_radius=self.agent_radius)
        self.dwa_solver = DWASolver(self.obs_mgr, self.world_size,
                                    self.agent_radius)
        self.rrt_solver = RRTSolver(self.obs_mgr, self.world_size,
                                    agent_radius=self.agent_radius)

        return self._get_obs(), {}

    def _get_obs(self):
        lidar = np.zeros(self.num_lidar_rays, dtype=np.float32)
        for i in range(self.num_lidar_rays):
            angle = self.agent.theta + 2 * math.pi * i / self.num_lidar_rays
            lidar[i] = self.obs_mgr.ray_cast(self.agent.x, self.agent.y,
                                             angle, self.lidar_range) / self.lidar_range

        agent_state = np.array([
            self.agent.x / self.world_size,
            self.agent.y / self.world_size,
            self.agent.theta / (2 * math.pi),
            self.agent.v / self.dwa_solver.max_speed,
            self.agent.omega / self.dwa_solver.max_yaw_rate,
        ], dtype=np.float32)

        dx = (self.goal[0] - self.agent.x) / self.world_size
        dy = (self.goal[1] - self.agent.y) / self.world_size
        dist = math.sqrt((self.goal[0] - self.agent.x) ** 2 +
                         (self.goal[1] - self.agent.y) ** 2) / (self.world_size * math.sqrt(2))

        algs = np.zeros(3, dtype=np.float32)
        if 0 <= self.last_algorithm <= 2:
            algs[self.last_algorithm] = 1.0

        time_rem = 1.0 - self.time_elapsed / self.max_episode_time

        return np.concatenate([lidar, agent_state, [dx, dy, dist], algs, [time_rem]]).astype(np.float32)

    def step(self, action):
        self.time_elapsed += self.dt
        self.obs_mgr.update_all(self.dt)

        if action != 2:
            self.rrt_cached_path = []
            self.rrt_path_index = 0

        if action == 0:
            v, omega = self._use_astar()
            self.last_algorithm = 0
        elif action == 1:
            v, omega = self._use_dwa()
            self.last_algorithm = 1
        elif action == 2:
            v, omega = self._use_rrt()
            self.last_algorithm = 2
        else:
            v, omega = self._use_auto()

        self.agent.theta += omega * self.dt
        new_x = self.agent.x + v * math.cos(self.agent.theta) * self.dt
        new_y = self.agent.y + v * math.sin(self.agent.theta) * self.dt
        self.agent.v = v
        self.agent.omega = omega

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
            self.agent.v = 0.0

        self.path_history.append((self.agent.x, self.agent.y))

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
            if len(self.path_history) >= 2:
                prev = self.path_history[-2]
                prev_dist = math.sqrt((prev[0] - self.goal[0]) ** 2 +
                                      (prev[1] - self.goal[1]) ** 2)
                reward = (prev_dist - dist_to_goal) * 10.0
            reward -= 0.1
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
            "algorithm": self.last_algorithm,
        }

    def _use_astar(self) -> tuple[float, float]:
        logger.debug("Using A-star")
        path = self.astar_solver.find_path((self.agent.x, self.agent.y), self.goal)
        if len(path) < 2:
            logger.debug("A-star finished")
            return self._pure_pursuit(self.goal)
        target = self._look_ahead(path, 1.0)
        logger.debug("A-star finished")
        return self._pure_pursuit(target)

    def _use_dwa(self) -> tuple[float, float]:
        logger.debug("Using DWA")
        res = self.dwa_solver.compute_velocity(self.agent, self.goal)
        logger.debug("DWA finished")
        return res

    def _use_rrt(self) -> tuple[float, float]:
        logger.debug("Using RRT")
        need_replan = False

        if not self.rrt_cached_path or self.rrt_path_index >= len(self.rrt_cached_path):
            need_replan = True
        else:
            target = self.rrt_cached_path[self.rrt_path_index]
            deviation = math.sqrt((self.agent.x - target[0]) ** 2 +
                                  (self.agent.y - target[1]) ** 2)
            if deviation > 2.0:
                need_replan = True

            if not need_replan and self.rrt_path_index + 1 < len(self.rrt_cached_path):
                next_pt = self.rrt_cached_path[self.rrt_path_index + 1]
                if not self.obs_mgr.segment_free(self.agent.x, self.agent.y,
                                                 next_pt[0], next_pt[1],
                                                 self.agent_radius):
                    need_replan = True

        if need_replan:
            self.rrt_cached_path = self.rrt_solver.find_path(
                (self.agent.x, self.agent.y), self.goal
            )
            self.rrt_path_index = 0

        if not self.rrt_cached_path or len(self.rrt_cached_path) < 2:
            logger.debug("RRT finished")
            return self._pure_pursuit(self.goal)

        while self.rrt_path_index < len(self.rrt_cached_path) - 1:
            wp = self.rrt_cached_path[self.rrt_path_index]
            if math.sqrt((self.agent.x - wp[0]) ** 2 +
                         (self.agent.y - wp[1]) ** 2) < 0.5:
                self.rrt_path_index += 1
            else:
                break

        target = self._look_ahead(self.rrt_cached_path[self.rrt_path_index:], 1.5)
        logger.debug("RRT finished")
        return self._pure_pursuit(target)

    def _use_auto(self) -> tuple[float, float]:
        candidates = []
        for algo_fn, algo_id in [(self._use_astar, 0), (self._use_dwa, 1), (self._use_rrt, 2)]:
            v, w = algo_fn()
            theta = self.agent.theta + w * self.dt
            nx_ = self.agent.x + v * math.cos(theta) * self.dt
            ny_ = self.agent.y + v * math.sin(theta) * self.dt
            d = math.sqrt((nx_ - self.goal[0]) ** 2 + (ny_ - self.goal[1]) ** 2)
            if self.obs_mgr.check_collision(nx_, ny_, self.agent_radius):
                d += 100.0
            candidates.append((d, v, w, algo_id))

        candidates.sort(key=lambda c: c[0])
        best = candidates[0]
        self.last_algorithm = best[3]
        return best[1], best[2]

    def _look_ahead(self, path: list[tuple[float, float]], dist: float) -> tuple[float, float]:
        if len(path) < 2:
            return path[-1] if path else self.goal
        acc = 0.0
        for i in range(1, len(path)):
            seg = math.sqrt((path[i][0] - path[i - 1][0]) ** 2 +
                            (path[i][1] - path[i - 1][1]) ** 2)
            acc += seg
            if acc >= dist:
                return path[i]
        return path[-1]

    def _pure_pursuit(self, target: tuple[float, float]) -> tuple[float, float]:
        dx = target[0] - self.agent.x
        dy = target[1] - self.agent.y
        angle_to = math.atan2(dy, dx)
        angle_diff = angle_to - self.agent.theta
        while angle_diff > math.pi: angle_diff -= 2 * math.pi
        while angle_diff < -math.pi: angle_diff += 2 * math.pi
        dist = math.sqrt(dx * dx + dy * dy)
        v = min(self.dwa_solver.max_speed, dist / self.dt)
        omega = np.clip(angle_diff / self.dt, -self.dwa_solver.max_yaw_rate,
                        self.dwa_solver.max_yaw_rate)
        if abs(angle_diff) > math.radians(45):
            v *= 0.3
        return v, omega

    def render(self, mode='human'):
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_facecolor('#f0f0f0')

        from matplotlib.transforms import Affine2D

        for obs in self.obs_mgr.obstacles:
            if isinstance(obs.shape, Circle):
                color = 'black' if obs.is_static() else 'orangered'
                alpha = 0.8 if obs.is_static() else 0.6
                c = plt.Circle((obs.shape.cx, obs.shape.cy), obs.shape.radius,
                               color=color, alpha=alpha)
                ax.add_patch(c)
                if not obs.is_static():
                    pts = [obs.predict_position(t) for t in np.arange(0, 3.0, 0.3)]
                    if len(pts) > 1:
                        arr = np.array(pts)
                        ax.plot(arr[:, 0], arr[:, 1], 'green', lw=0.8, alpha=1)
            else:
                rs = obs.shape
                color = '#4a4a4a' if obs.is_static() else 'orange'
                alpha = 0.9 if obs.is_static() else 0.6
                rect = patches.Rectangle((rs.x, rs.y), rs.width, rs.height,
                                         linewidth=0.5, edgecolor='#2a2a2a',
                                         facecolor=color, alpha=alpha)
                if abs(rs.angle) > 1e-6:
                    t = Affine2D().rotate_around(rs.x + rs.width / 2,
                                                 rs.y + rs.height / 2,
                                                 rs.angle) + ax.transData
                    rect.set_transform(t)
                ax.add_patch(rect)

        if self.rrt_cached_path and len(self.rrt_cached_path) > 1:
            rrt_arr = np.array(self.rrt_cached_path)
            ax.plot(rrt_arr[:, 0], rrt_arr[:, 1], 'g--', linewidth=1.5,
                    alpha=0.5, label='RRT plan')
            ax.scatter(rrt_arr[:, 0], rrt_arr[:, 1], c='green', s=15, alpha=0.5, zorder=8)

        ax.scatter(*self.start, c='lime', s=300, marker='o', zorder=10,
                   edgecolors='darkgreen', linewidths=2, label='Start')
        ax.scatter(*self.goal, c='red', s=400, marker='*', zorder=10,
                   edgecolors='darkred', linewidths=2, label='Goal')

        if len(self.path_history) > 1:
            pa = np.array(self.path_history)
            ax.plot(pa[:, 0], pa[:, 1], 'b-', lw=2, alpha=0.7, label='Traveled path')

        ac = plt.Circle((self.agent.x, self.agent.y), self.agent_radius,
                        color='blue', alpha=0.8, zorder=11)
        ax.add_patch(ac)
        al = self.agent_radius * 2
        ax.arrow(self.agent.x, self.agent.y,
                 al * math.cos(self.agent.theta), al * math.sin(self.agent.theta),
                 head_width=0.15, head_length=0.1, fc='cyan', ec='blue', zorder=12)

        for i in range(self.num_lidar_rays):
            angle = self.agent.theta + 2 * math.pi * i / self.num_lidar_rays
            d = self.obs_mgr.ray_cast(self.agent.x, self.agent.y, angle, self.lidar_range)
            ex = self.agent.x + d * math.cos(angle)
            ey = self.agent.y + d * math.sin(angle)
            clr = 'yellow' if d < self.lidar_range else 'lightgray'
            ax.plot([self.agent.x, ex], [self.agent.y, ey], color=clr, lw=0.5, alpha=0.3)

        ax.set_xlim(-0.5, self.world_size + 0.5)
        ax.set_ylim(-0.5, self.world_size + 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right', fontsize=9)

        dist = math.sqrt((self.agent.x - self.goal[0]) ** 2 +
                         (self.agent.y - self.goal[1]) ** 2)
        algo_names = {0: 'A*', 1: 'DWA', 2: 'RRT', -1: 'None'}
        ax.set_title(
            f'Maze Navigation\n'
            f'Time: {self.time_elapsed:.1f}s | Dist: {dist:.2f} | '
            f'Last algo: {algo_names.get(self.last_algorithm, "Auto")} | '
            f'Walls: {len(self.obs_mgr.obstacles)}',
            fontsize=12
        )
        plt.tight_layout()
        plt.show()
