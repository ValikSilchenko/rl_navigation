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
    """Базовый класс препятствия в непрерывном 2D-пространстве."""

    def __init__(self, shape: Shape, world_size: float):
        self.shape = shape
        self.world_size = world_size
        self.initial_shape = self._copy_shape(shape)

    @staticmethod
    def _copy_shape(shape: Shape) -> Shape:
        if isinstance(shape, Circle):
            return Circle(shape.cx, shape.cy, shape.radius)
        else:
            return Rectangle(shape.x, shape.y, shape.width, shape.height, shape.angle)

    @abstractmethod
    def is_static(self) -> bool:
        pass

    @abstractmethod
    def update(self, dt: float) -> None:
        pass

    @abstractmethod
    def predict_position(self, t: float) -> tuple[float, float]:
        """Предсказывает центр препятствия через время t."""
        pass

    def get_center(self) -> tuple[float, float]:
        if isinstance(self.shape, Circle):
            return (self.shape.cx, self.shape.cy)
        else:
            return (self.shape.x + self.shape.width / 2,
                    self.shape.y + self.shape.height / 2)

    def contains(self, x: float, y: float) -> bool:
        return self.shape.contains(x, y)

    def distance_to(self, x: float, y: float) -> float:
        return self.shape.distance_to(x, y)

    def intersects_segment(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        return self.shape.intersects_segment(x1, y1, x2, y2)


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

        # Patrol
        self.patrol_points = patrol_points or [self.get_center()]
        self.patrol_index = 0
        self.patrol_direction = 1

        # Random walk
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
            # Отражение от стен
            if self.shape.cx - self.shape.radius < 0:
                self.shape.cx = self.shape.radius
                self.vx = abs(self.vx)
            if self.shape.cx + self.shape.radius > self.world_size:
                self.shape.cx = self.world_size - self.shape.radius
                self.vx = -abs(self.vx)
            if self.shape.cy - self.shape.radius < 0:
                self.shape.cy = self.shape.radius
                self.vy = abs(self.vy)
            if self.shape.cy + self.shape.radius > self.world_size:
                self.shape.cy = self.world_size - self.shape.radius
                self.vy = -abs(self.vy)
        else:
            self.shape.x += dx
            self.shape.y += dy
            # Отражение
            if self.shape.x < 0:
                self.shape.x = 0
                self.vx = abs(self.vx)
            if self.shape.x + self.shape.width > self.world_size:
                self.shape.x = self.world_size - self.shape.width
                self.vx = -abs(self.vx)
            if self.shape.y < 0:
                self.shape.y = 0
                self.vy = abs(self.vy)
            if self.shape.y + self.shape.height > self.world_size:
                self.shape.y = self.world_size - self.shape.height
                self.vy = -abs(self.vy)

    def _update_linear(self, dt: float):
        self._move_shape(self.vx * dt, self.vy * dt)

    def _update_patrol(self, dt: float):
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
                self.patrol_index = max(0, min(self.patrol_index,
                                               len(self.patrol_points) - 1))
            return

        move_dist = min(self.speed * dt, dist)
        nx_d = dx / dist * move_dist
        ny_d = dy / dist * move_dist
        self._move_shape(nx_d, ny_d)

    def _update_random_walk(self, dt: float):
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
        elif self.pattern == MovementPattern.PATROL:
            # Упрощённое предсказание — линейная экстраполяция к текущей цели
            if len(self.patrol_points) >= 2:
                target = self.patrol_points[self.patrol_index]
                dx, dy = target[0] - cx, target[1] - cy
                dist = math.sqrt(dx * dx + dy * dy)
                if dist > 0.01:
                    move = min(self.speed * t, dist)
                    return (cx + dx / dist * move, cy + dy / dist * move)
            return (cx, cy)
        else:
            return (cx + self.vx * t, cy + self.vy * t)


class ObstacleManager:
    def __init__(self, world_size: float, num_static: int = 10,
                 num_dynamic: int = 5, min_obstacle_size: float = 0.3,
                 max_obstacle_size: float = 1.5):
        self.world_size = world_size
        self.num_static = num_static
        self.num_dynamic = num_dynamic
        self.min_size = min_obstacle_size
        self.max_size = max_obstacle_size
        self.obstacles: list[Obstacle] = []

    def generate(self, start: tuple[float, float], goal: tuple[float, float],
                 agent_radius: float = 0.3) -> None:
        self.obstacles.clear()
        forbidden_centers = [start, goal]
        min_clearance = agent_radius + self.max_size + 0.5

        # --- Статические ---
        for _ in range(self.num_static):
            obs = self._create_random_obstacle(
                forbidden_centers, min_clearance, is_dynamic=False)
            if obs is not None:
                self.obstacles.append(obs)
                forbidden_centers.append(obs.get_center())

        # --- Динамические ---
        for _ in range(self.num_dynamic):
            obs = self._create_random_obstacle(
                forbidden_centers, min_clearance, is_dynamic=True)
            if obs is not None:
                self.obstacles.append(obs)
                forbidden_centers.append(obs.get_center())

    def _create_random_obstacle(self, forbidden: list[tuple[float, float]],
                                clearance: float, is_dynamic: bool,
                                max_attempts: int = 1000) -> Optional[Obstacle]:
        for _ in range(max_attempts):
            use_circle = np.random.random() < 0.5

            if use_circle:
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

            # Проверяем clearance
            too_close = False
            for fc in forbidden:
                dist = math.sqrt((center[0] - fc[0]) ** 2 + (center[1] - fc[1]) ** 2)
                if dist < clearance:
                    too_close = True
                    break

            if too_close:
                continue

            if is_dynamic:
                pattern = np.random.choice([
                    MovementPattern.LINEAR,
                    MovementPattern.PATROL,
                    MovementPattern.RANDOM_WALK
                ])
                speed = np.random.uniform(0.2, 1.0)

                if pattern == MovementPattern.LINEAR:
                    angle = np.random.uniform(0, 2 * math.pi)
                    vx = speed * math.cos(angle)
                    vy = speed * math.sin(angle)
                    return DynamicObstacle(shape, self.world_size,
                                           pattern=pattern,
                                           velocity=(vx, vy), speed=speed)
                elif pattern == MovementPattern.PATROL:
                    pts = self._generate_patrol_path(center, 3, 6)
                    return DynamicObstacle(shape, self.world_size,
                                           pattern=pattern,
                                           patrol_points=pts, speed=speed)
                else:
                    return DynamicObstacle(shape, self.world_size,
                                           pattern=pattern, speed=speed)
            else:
                return StaticObstacle(shape, self.world_size)
        return None

    def _generate_patrol_path(self, center: tuple[float, float],
                              min_pts: int, max_pts: int) -> list[tuple[float, float]]:
        n = np.random.randint(min_pts, max_pts + 1)
        pts = [center]
        for _ in range(n - 1):
            angle = np.random.uniform(0, 2 * math.pi)
            dist = np.random.uniform(1.0, 3.0)
            nx_ = pts[-1][0] + dist * math.cos(angle)
            ny_ = pts[-1][1] + dist * math.sin(angle)
            nx_ = np.clip(nx_, 1.0, self.world_size - 1.0)
            ny_ = np.clip(ny_, 1.0, self.world_size - 1.0)
            pts.append((nx_, ny_))
        return pts

    def update_all(self, dt: float) -> None:
        for obs in self.obstacles:
            obs.update(dt)

    def check_collision(self, x: float, y: float, radius: float = 0.0) -> bool:
        for obs in self.obstacles:
            if obs.distance_to(x, y) <= radius:
                return True
        return False

    def ray_cast(self, ox: float, oy: float, angle: float,
                 max_range: float, step: float = 0.05) -> float:
        """Лучевое зондирование: возвращает дистанцию до ближайшего препятствия."""
        dx = math.cos(angle) * step
        dy = math.sin(angle) * step
        x, y = ox, oy
        dist = 0.0

        while dist < max_range:
            x += dx
            y += dy
            dist += step

            # Граница мира
            if x < 0 or x > self.world_size or y < 0 or y > self.world_size:
                return dist

            for obs in self.obstacles:
                if obs.contains(x, y):
                    return dist

        return max_range

    def get_nearest_distance(self, x: float, y: float) -> float:
        min_d = float('inf')
        for obs in self.obstacles:
            d = obs.distance_to(x, y)
            if d < min_d:
                min_d = d
        return min_d

    def segment_free(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        for obs in self.obstacles:
            if obs.intersects_segment(x1, y1, x2, y2):
                return False
        return True

    def get_dynamic_obstacles(self) -> list[DynamicObstacle]:
        return [o for o in self.obstacles if not o.is_static()]
