import logging
import random

from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional
from collections import deque

import numpy as np

from primitives import *

logger = logging.getLogger(__name__)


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
                self.shape.cx = r;
                self.vx = abs(self.vx)
            if self.shape.cx + r > self.world_size:
                self.shape.cx = self.world_size - r;
                self.vx = -abs(self.vx)
            if self.shape.cy - r < 0:
                self.shape.cy = r;
                self.vy = abs(self.vy)
            if self.shape.cy + r > self.world_size:
                self.shape.cy = self.world_size - r;
                self.vy = -abs(self.vy)
        else:
            self.shape.x += dx
            self.shape.y += dy
            if self.shape.x < 0:
                self.shape.x = 0;
                self.vx = abs(self.vx)
            if self.shape.x + self.shape.width > self.world_size:
                self.shape.x = self.world_size - self.shape.width;
                self.vx = -abs(self.vx)
            if self.shape.y < 0:
                self.shape.y = 0;
                self.vy = abs(self.vy)
            if self.shape.y + self.shape.height > self.world_size:
                self.shape.y = self.world_size - self.shape.height;
                self.vy = -abs(self.vy)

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


class MazeGenerator:
    """
    Генератор лабиринта на основе алгоритма рекурсивного бэктрекинга (Randomized DFS).
    Создаёт лабиринт на сетке, затем конвертирует его в набор стен (Rectangle)
    в непрерывном пространстве.
    """

    def __init__(self, world_size: float, agent_radius: float = 0.25,
                 safety_margin: float = 0.3, rng: random.Random = None):
        self.world_size = world_size
        self.agent_radius = agent_radius
        self.safety_margin = safety_margin
        self.rng = rng or random.Random()

        self.min_passage = 2 * agent_radius + 2 * safety_margin
        self.wall_thickness = max(0.3, agent_radius)

        self.base_cell_size = self.min_passage + self.wall_thickness

        self.border = self.wall_thickness
        usable = world_size - 2 * self.border
        self.cols = max(3, int(usable / self.base_cell_size))
        self.rows = max(3, int(usable / self.base_cell_size))

        self.cell_w = usable / self.cols
        self.cell_h = usable / self.rows

    def generate(self) -> tuple[list[Rectangle], list[tuple[int, int]]]:
        """
        Возвращает:
          - список Rectangle (стены)
          - список свободных ячеек (row, col) для размещения агента/цели
        """
        logger.debug("Generating maze...")

        maze = self._generate_maze_grid()

        logger.debug("Adding obstacles...")

        self._add_dead_ends(maze)
        self._add_small_obstacles(maze)

        passage_widths = self._compute_passage_widths()

        logger.debug("Getting map walls...")
        walls = self._maze_to_walls(maze, passage_widths)

        walls.extend(self._border_walls())

        free_cells = []
        for r in range(self.rows):
            for c in range(self.cols):
                free_cells.append((r, c))

        return walls, free_cells

    def _generate_maze_grid(self) -> dict:
        """
        Генерирует лабиринт для заданных условий.
        Возвращает dict: (r, c) -> set of (nr, nc) куда есть проход.
        """
        visited = set()
        passages = {}
        for r in range(self.rows):
            for c in range(self.cols):
                passages[(r, c)] = set()

        stack = []
        start = (self.rng.randint(0, self.rows - 1), self.rng.randint(0, self.cols - 1))
        visited.add(start)
        stack.append(start)

        while stack:
            current = stack[-1]
            r, c = current
            neighbors = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in visited:
                    neighbors.append((nr, nc))

            if neighbors:
                next_cell = self.rng.choice(neighbors)
                passages[current].add(next_cell)
                passages[next_cell].add(current)
                visited.add(next_cell)
                stack.append(next_cell)
            else:
                stack.pop()

        return passages

    def _add_dead_ends(self, passages: dict):
        """
        Добавляет дополнительные тупики, закрывая некоторые проходы.
        Делается путём удаления некоторых связей у ячеек с 3+ связями.
        """
        cells = list(passages.keys())
        self.rng.shuffle(cells)
        num_dead_ends = max(1, len(cells) // 8)
        added = 0

        for cell in cells:
            if added >= num_dead_ends:
                break
            if len(passages[cell]) >= 3:
                neighbors = list(passages[cell])
                to_remove = self.rng.choice(neighbors)
                passages[cell].discard(to_remove)
                passages[to_remove].discard(cell)

                if self._is_connected(passages):
                    added += 1
                else:
                    passages[cell].add(to_remove)
                    passages[to_remove].add(cell)

    def _add_small_obstacles(self, passages: dict):
        """
        Добавляет дополнительные проходы (ломаем стены), чтобы создать альтернативные пути.
        Это создаёт петли — агент может выбирать разные маршруты.
        """
        cells = list(passages.keys())
        num_extra = max(1, len(cells) // 6)
        added = 0

        for _ in range(num_extra * 10):
            if added >= num_extra:
                break
            cell = self.rng.choice(cells)
            r, c = cell
            neighbors_all = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    if (nr, nc) not in passages[cell]:
                        neighbors_all.append((nr, nc))

            if neighbors_all:
                to_add = self.rng.choice(neighbors_all)
                passages[cell].add(to_add)
                passages[to_add].add(cell)
                added += 1

    def _is_connected(self, passages: dict) -> bool:
        """Проверяет связность лабиринта через BFS."""
        if not passages:
            return True
        start = next(iter(passages))
        visited = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            cell = queue.popleft()
            for neighbor in passages[cell]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return len(visited) == len(passages)

    def _compute_passage_widths(self) -> dict:
        """
        Назначает разную ширину проходов между ячейками.
        Возвращает dict: ((r1,c1),(r2,c2)) -> width_factor (1.0 .. 1.8)
        """
        widths = {}
        for r in range(self.rows):
            for c in range(self.cols):
                for dr, dc in [(0, 1), (1, 0)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        key = ((r, c), (nr, nc))
                        factor = self.rng.uniform(1.0, 1.8)
                        widths[key] = factor
                        widths[((nr, nc), (r, c))] = factor
        return widths

    def _cell_center(self, r: int, c: int) -> tuple[float, float]:
        """Возвращает центр ячейки в мировых координатах."""
        cx = self.border + (c + 0.5) * self.cell_w
        cy = self.border + (r + 0.5) * self.cell_h
        return cx, cy

    def cell_center(self, r: int, c: int) -> tuple[float, float]:
        """Публичный доступ к центру ячейки."""
        return self._cell_center(r, c)

    def _maze_to_walls(self, passages: dict, passage_widths: dict) -> list[Rectangle]:
        """
        Конвертирует сетку лабиринта в набор прямоугольных стен.

        Стены размещаются между ячейками, где нет прохода.
        Также размещаются угловые столбики на пересечениях стен.
        """
        walls = []
        wt = self.wall_thickness

        for r in range(self.rows - 1):
            for c in range(self.cols):
                cell = (r, c)
                below = (r + 1, c)
                if below not in passages[cell]:
                    x_left = self.border + c * self.cell_w
                    y_wall = self.border + (r + 1) * self.cell_h - wt / 2
                    w = self.cell_w
                    h = wt
                    walls.append(Rectangle(x_left, y_wall, w, h, 0.0))

        for r in range(self.rows):
            for c in range(self.cols - 1):
                cell = (r, c)
                right = (r, c + 1)
                if right not in passages[cell]:
                    x_wall = self.border + (c + 1) * self.cell_w - wt / 2
                    y_bottom = self.border + r * self.cell_h
                    w = wt
                    h = self.cell_h
                    walls.append(Rectangle(x_wall, y_bottom, w, h, 0.0))

        for r in range(self.rows + 1):
            for c in range(self.cols + 1):
                has_wall = False

                if 0 <= r - 1 < self.rows and 0 <= c - 1 < self.cols and 0 <= r < self.rows:
                    if (r, c - 1) not in passages.get((r - 1, c - 1), set()):
                        has_wall = True
                if 0 <= r - 1 < self.rows and 0 <= c < self.cols and 0 <= r < self.rows:
                    if (r, c) not in passages.get((r - 1, c), set()):
                        has_wall = True
                if 0 <= r - 1 < self.rows and 0 <= c - 1 < self.cols and 0 <= c < self.cols:
                    if (r - 1, c) not in passages.get((r - 1, c - 1), set()):
                        has_wall = True
                if 0 <= r < self.rows and 0 <= c - 1 < self.cols and 0 <= c < self.cols:
                    if (r, c) not in passages.get((r, c - 1), set()):
                        has_wall = True

                if r == 0 or r == self.rows or c == 0 or c == self.cols:
                    has_wall = True

                if has_wall:
                    px = self.border + c * self.cell_w - wt / 2
                    py = self.border + r * self.cell_h - wt / 2
                    walls.append(Rectangle(px, py, wt, wt, 0.0))

        walls.extend(self._add_passage_obstacles(passages))

        return walls

    def _add_passage_obstacles(self, passages: dict) -> list[Rectangle]:
        """
        Добавляет небольшие препятствия внутри проходов, которые можно обходить.
        Размещаются не по центру прохода, чтобы оставить место для агента.
        """
        obstacles = []
        cells = list(passages.keys())
        num_obstacles = max(1, len(cells) // 5)
        self.rng.shuffle(cells)

        placed = 0
        for cell in cells:
            if placed >= num_obstacles:
                break
            r, c = cell
            if len(passages[cell]) < 2:
                continue

            cx, cy = self._cell_center(r, c)

            obs_size = self.agent_radius * 0.8
            offset = self.min_passage * 0.2
            ox = cx + self.rng.uniform(-offset, offset)
            oy = cy + self.rng.uniform(-offset, offset)

            obstacles.append(Rectangle(
                ox - obs_size / 2, oy - obs_size / 2,
                obs_size, obs_size, 0.0
            ))
            placed += 1

        return obstacles

    def _border_walls(self) -> list[Rectangle]:
        """Стены по периметру мира."""
        ws = self.world_size
        wt = self.wall_thickness
        return [
            Rectangle(0, 0, ws, wt, 0.0),  # нижняя
            Rectangle(0, ws - wt, ws, wt, 0.0),  # верхняя
            Rectangle(0, 0, wt, ws, 0.0),  # левая
            Rectangle(ws - wt, 0, wt, ws, 0.0),  # правая
        ]

    def pick_start_goal(self, free_cells: list[tuple[int, int]],
                        min_distance_cells: int = None) -> tuple[tuple[float, float], tuple[float, float]]:
        """
        Выбирает стартовую и конечную позиции в разных ячейках лабиринта.
        Гарантирует минимальное расстояние между ними.
        """
        logger.debug("Picking start and goal points...")

        if min_distance_cells is None:
            min_distance_cells = max(2, (self.rows + self.cols) // 3)

        start_cell = self.rng.choice(free_cells)

        filtered_cells = []
        for cell in free_cells:
            if cell == start_cell:
                continue

            dist = abs(start_cell[0] - cell[0]) + abs(start_cell[1] - cell[1])
            if dist < min_distance_cells:
                continue

            filtered_cells.append(cell)

        assert len(filtered_cells) > 0
        goal_cell = self.rng.choice(filtered_cells)
        assert goal_cell != start_cell
        dist = abs(start_cell[0] - goal_cell[0]) + abs(start_cell[1] - goal_cell[1])
        assert dist >= min_distance_cells

        start = self._cell_center(start_cell[0], start_cell[1])
        goal = self._cell_center(goal_cell[0], goal_cell[1])
        return start, goal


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
        self.maze_generator: Optional[MazeGenerator] = None

    def generate(self, start: tuple[float, float], goal: tuple[float, float],
                 agent_radius: float = 0.3) -> None:
        """
        Генерирует лабиринт. start и goal используются для проверки,
        что они не внутри стены (при генерации из env они уже выбираются
        через MazeGenerator.pick_start_goal).
        """
        self.obstacles.clear()

        if self.maze_generator is None:
            self.maze_generator = MazeGenerator(
                self.world_size, agent_radius, safety_margin=0.3
            )

        walls, free_cells = self.maze_generator.generate()

        for wall_rect in walls:
            self.obstacles.append(StaticObstacle(wall_rect, self.world_size))

    def generate_maze(self, agent_radius: float = 0.25) -> tuple[
        list[tuple[int, int]], 'MazeGenerator']:
        """
        Генерирует лабиринт и возвращает свободные ячейки и генератор.
        Используется окружением для выбора start/goal до вызова generate.
        """
        self.obstacles.clear()

        self.maze_generator = MazeGenerator(
            self.world_size, agent_radius, safety_margin=0.3
        )

        walls, free_cells = self.maze_generator.generate()

        for wall_rect in walls:
            self.obstacles.append(StaticObstacle(wall_rect, self.world_size))

        return free_cells, self.maze_generator

    def _create_random(self, forbidden, clearance, is_dynamic, attempts=100):
        """Оставлен для совместимости (динамические препятствия)."""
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
            x += dx;
            y += dy;
            dist += step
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
