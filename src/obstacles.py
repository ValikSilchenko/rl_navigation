from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional

import numpy as np

from primitives import *


class MovementPattern(Enum):
    STATIC = "static"
    RANDOM_WALK = "random_walk"
    PATROL = "patrol"
    LINEAR = "linear"


class Obstacle(ABC):
    def __init__(self, shape: Shape, world_size: float):
        self.shape = shape
        self.world_size = world_size

    @abstractmethod
    def is_static(self) -> bool:
        pass

    @abstractmethod
    def update(self, dt: float) -> None:
        pass

    @abstractmethod
    def predict_position(self, t: float) -> tuple[float, float]:
        pass

    def get_center(self) -> tuple[float, float]:
        if isinstance(self.shape, Circle):
            return (self.shape.cx, self.shape.cy)
        return (self.shape.x + self.shape.width / 2,
                self.shape.y + self.shape.height / 2)

    def contains(self, x: float, y: float) -> bool:
        return self.shape.contains(x, y)

    def distance_to(self, x: float, y: float) -> float:
        return self.shape.distance_to(x, y)

    def intersects_segment(self, x1, y1, x2, y2) -> bool:
        return self.shape.intersects_segment(x1, y1, x2, y2)

    def get_effective_radius(self) -> float:
        if isinstance(self.shape, Circle):
            return self.shape.radius
        return max(self.shape.width, self.shape.height) / 2


class StaticObstacle(Obstacle):
    def __init__(self, shape: Shape, world_size: float):
        super().__init__(shape, world_size)

    def is_static(self) -> bool:
        return True

    def update(self, dt: float) -> None:
        pass

    def predict_position(self, t: float) -> tuple[float, float]:
        return self.get_center()


class DynamicObstacle(Obstacle):
    def __init__(self, shape: Shape, world_size: float,
                 pattern: MovementPattern = MovementPattern.LINEAR,
                 velocity: tuple[float, float] = (0.0, 0.0),
                 patrol_points: Optional[list[tuple[float, float]]] = None,
                 speed: float = 0.5):
        super().__init__(shape, world_size)
        self.pattern = pattern
        self.vx, self.vy = velocity
        self.speed = speed
        self.time_alive = 0.0
        self.patrol_points = patrol_points or [self.get_center()]
        self.patrol_index = 0
        self.patrol_direction = 1
        self.rw_timer = 0.0
        self.rw_interval = np.random.uniform(0.5, 2.0)

    def is_static(self) -> bool:
        return False

    def update(self, dt: float) -> None:
        self.time_alive += dt
        if self.pattern == MovementPattern.LINEAR:
            self._update_linear(dt)
        elif self.pattern == MovementPattern.PATROL:
            self._update_patrol(dt)
        elif self.pattern == MovementPattern.RANDOM_WALK:
            self._update_random_walk(dt)

    def _move_shape(self, dx: float, dy: float):
        if isinstance(self.shape, Circle):
            self.shape.cx += dx
            self.shape.cy += dy
            r = self.shape.radius
            if self.shape.cx - r < 0:
                self.shape.cx = r; self.vx = abs(self.vx)
            if self.shape.cx + r > self.world_size:
                self.shape.cx = self.world_size - r; self.vx = -abs(self.vx)
            if self.shape.cy - r < 0:
                self.shape.cy = r; self.vy = abs(self.vy)
            if self.shape.cy + r > self.world_size:
                self.shape.cy = self.world_size - r; self.vy = -abs(self.vy)
        else:
            self.shape.x += dx
            self.shape.y += dy
            if self.shape.x < 0:
                self.shape.x = 0; self.vx = abs(self.vx)
            if self.shape.x + self.shape.width > self.world_size:
                self.shape.x = self.world_size - self.shape.width; self.vx = -abs(self.vx)
            if self.shape.y < 0:
                self.shape.y = 0; self.vy = abs(self.vy)
            if self.shape.y + self.shape.height > self.world_size:
                self.shape.y = self.world_size - self.shape.height; self.vy = -abs(self.vy)

    def _update_linear(self, dt):
        self._move_shape(self.vx * dt, self.vy * dt)

    def _update_patrol(self, dt):
        if len(self.patrol_points) < 2:
            return
        target = self.patrol_points[self.patrol_index]
        cx, cy = self.get_center()
        dx, dy = target[0] - cx, target[1] - cy
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.1:
            self.patrol_index += self.patrol_direction
            if self.patrol_index >= len(self.patrol_points) or self.patrol_index < 0:
                self.patrol_direction *= -1
                self.patrol_index += 2 * self.patrol_direction
                self.patrol_index = max(0, min(self.patrol_index, len(self.patrol_points) - 1))
            return
        move_dist = min(self.speed * dt, dist)
        self._move_shape(dx / dist * move_dist, dy / dist * move_dist)

    def _update_random_walk(self, dt):
        self.rw_timer += dt
        if self.rw_timer >= self.rw_interval:
            angle = np.random.uniform(0, 2 * math.pi)
            self.vx = self.speed * math.cos(angle)
            self.vy = self.speed * math.sin(angle)
            self.rw_timer = 0.0
            self.rw_interval = np.random.uniform(0.5, 2.0)
        self._move_shape(self.vx * dt, self.vy * dt)

    def predict_position(self, t: float) -> tuple[float, float]:
        cx, cy = self.get_center()
        if self.pattern == MovementPattern.LINEAR:
            return (cx + self.vx * t, cy + self.vy * t)
        elif self.pattern == MovementPattern.PATROL and len(self.patrol_points) >= 2:
            target = self.patrol_points[self.patrol_index]
            dx, dy = target[0] - cx, target[1] - cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist > 0.01:
                move = min(self.speed * t, dist)
                return (cx + dx / dist * move, cy + dy / dist * move)
        return (cx + self.vx * t, cy + self.vy * t)


class ObstacleManager:
    def __init__(self, world_size: float, num_static: int = 10,
                 num_dynamic: int = 5, min_size: float = 0.3,
                 max_size: float = 1.5):
        self.world_size = world_size
        self.num_static = num_static
        self.num_dynamic = num_dynamic
        self.min_size = min_size
        self.max_size = max_size
        self.obstacles: list[Obstacle] = []

    def generate(self, start: tuple[float, float], goal: tuple[float, float],
                 agent_radius: float = 0.3) -> None:
        self.obstacles.clear()
        forbidden = [start, goal]
        clearance = agent_radius + self.max_size + 0.5
        for _ in range(self.num_static):
            obs = self._create_random(forbidden, clearance, False)
            if obs:
                self.obstacles.append(obs)
                forbidden.append(obs.get_center())
        for _ in range(self.num_dynamic):
            obs = self._create_random(forbidden, clearance, True)
            if obs:
                self.obstacles.append(obs)
                forbidden.append(obs.get_center())

    def _create_random(self, forbidden, clearance, is_dynamic, attempts=100):
        for _ in range(attempts):
            if np.random.random() < 0.5:
                r = np.random.uniform(self.min_size, self.max_size)
                cx = np.random.uniform(r, self.world_size - r)
                cy = np.random.uniform(r, self.world_size - r)
                shape = Circle(cx, cy, r)
                center = (cx, cy)
            else:
                w = np.random.uniform(self.min_size, self.max_size * 2)
                h = np.random.uniform(self.min_size, self.max_size)
                angle = np.random.uniform(0, math.pi)
                x = np.random.uniform(0, self.world_size - w)
                y = np.random.uniform(0, self.world_size - h)
                shape = Rectangle(x, y, w, h, angle)
                center = (x + w / 2, y + h / 2)
            if any(math.sqrt((center[0] - f[0]) ** 2 + (center[1] - f[1]) ** 2) < clearance
                   for f in forbidden):
                continue
            if not is_dynamic:
                return StaticObstacle(shape, self.world_size)
            pattern = np.random.choice([MovementPattern.LINEAR,
                                        MovementPattern.PATROL,
                                        MovementPattern.RANDOM_WALK])
            speed = np.random.uniform(0.2, 1.0)
            if pattern == MovementPattern.LINEAR:
                a = np.random.uniform(0, 2 * math.pi)
                return DynamicObstacle(shape, self.world_size, pattern,
                                       (speed * math.cos(a), speed * math.sin(a)), speed=speed)
            elif pattern == MovementPattern.PATROL:
                pts = self._patrol_path(center)
                return DynamicObstacle(shape, self.world_size, pattern,
                                       patrol_points=pts, speed=speed)
            else:
                return DynamicObstacle(shape, self.world_size, pattern, speed=speed)
        return None

    def _patrol_path(self, center):
        pts = [center]
        cur = center
        for _ in range(np.random.randint(2, 6)):
            a = np.random.uniform(0, 2 * math.pi)
            d = np.random.uniform(1.0, 3.0)
            nx_ = np.clip(cur[0] + d * math.cos(a), 1, self.world_size - 1)
            ny_ = np.clip(cur[1] + d * math.sin(a), 1, self.world_size - 1)
            pts.append((nx_, ny_))
            cur = (nx_, ny_)
        return pts

    def update_all(self, dt: float):
        for obs in self.obstacles:
            obs.update(dt)

    def check_collision(self, x: float, y: float, radius: float = 0.0) -> bool:
        for obs in self.obstacles:
            if obs.distance_to(x, y) <= radius:
                return True
        return False

    def segment_collision(self, x1, y1, x2, y2, agent_radius: float = 0.0) -> bool:
        """Проверяет, пересекает ли отрезок (с учётом радиуса агента) какое-либо препятствие."""
        n_samples = max(int(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) / 0.05), 10)
        for i in range(n_samples + 1):
            t = i / n_samples
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            if px < 0 or px > self.world_size or py < 0 or py > self.world_size:
                return True
            if self.check_collision(px, py, agent_radius):
                return True
        return False

    def segment_free(self, x1, y1, x2, y2, agent_radius: float = 0.0) -> bool:
        return not self.segment_collision(x1, y1, x2, y2, agent_radius)

    def ray_cast(self, ox, oy, angle, max_range, step=0.05):
        dx = math.cos(angle) * step
        dy = math.sin(angle) * step
        x, y, dist = ox, oy, 0.0
        while dist < max_range:
            x += dx; y += dy; dist += step
            if x < 0 or x > self.world_size or y < 0 or y > self.world_size:
                return dist
            for obs in self.obstacles:
                if obs.contains(x, y):
                    return dist
        return max_range

    def get_nearest_distance(self, x, y):
        return min((obs.distance_to(x, y) for obs in self.obstacles), default=float('inf'))

    def get_dynamic_obstacles(self) -> list[DynamicObstacle]:
        return [o for o in self.obstacles if not o.is_static()]
