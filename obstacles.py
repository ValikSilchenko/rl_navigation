from abc import ABC, abstractmethod
from enum import Enum
from typing import List, Tuple, Set, Optional

import numpy as np


class MovementPattern(Enum):
    STATIC = "static"
    RANDOM_WALK = "random_walk"
    PATROL = "patrol"


class Obstacle(ABC):
    """Базовый класс препятствия."""

    def __init__(self, position: Tuple[int, int], grid_size: int):
        self.position = position
        self.grid_size = grid_size
        self.initial_position = position

    @abstractmethod
    def is_static(self) -> bool:
        pass

    @abstractmethod
    def update(self, grid: np.ndarray, occupied: Set[Tuple[int, int]]) -> None:
        """Обновляет позицию препятствия на каждом шаге среды."""
        pass

    @abstractmethod
    def predict_positions(self, steps: int) -> List[Tuple[int, int]]:
        """Предсказывает будущие позиции препятствия на `steps` шагов вперёд."""
        pass

    def get_position(self) -> Tuple[int, int]:
        return self.position


class StaticObstacle(Obstacle):
    """Статическое препятствие — не двигается."""

    def __init__(self, position: Tuple[int, int], grid_size: int):
        super().__init__(position, grid_size)

    def is_static(self) -> bool:
        return True

    def update(self, grid: np.ndarray, occupied: Set[Tuple[int, int]]) -> None:
        pass  # Не двигается

    def predict_positions(self, steps: int) -> List[Tuple[int, int]]:
        return [self.position] * steps


class DynamicObstacle(Obstacle):
    """Динамическое препятствие — двигается по заданному паттерну."""

    def __init__(self, position: Tuple[int, int], grid_size: int,
                 pattern: MovementPattern = MovementPattern.RANDOM_WALK,
                 patrol_points: Optional[List[Tuple[int, int]]] = None,
                 move_probability: float = 0.5):
        super().__init__(position, grid_size)
        self.pattern = pattern
        self.move_probability = move_probability

        # Для патрулирования
        if patrol_points is not None:
            self.patrol_points = patrol_points
        else:
            self.patrol_points = [position]
        self.patrol_index = 0
        self.patrol_direction = 1  # +1 вперёд, -1 назад по маршруту

        # Направления ортогональных шагов
        self.directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    def is_static(self) -> bool:
        return False

    def update(self, grid: np.ndarray, occupied: Set[Tuple[int, int]]) -> None:
        if self.pattern == MovementPattern.RANDOM_WALK:
            self._random_walk(grid, occupied)
        elif self.pattern == MovementPattern.PATROL:
            self._patrol(grid, occupied)

    def _random_walk(self, grid: np.ndarray, occupied: Set[Tuple[int, int]]) -> None:
        if np.random.random() > self.move_probability:
            return

        np.random.shuffle(self.directions)
        for di, dj in self.directions:
            ni, nj = self.position[0] + di, self.position[1] + dj
            if (0 <= ni < self.grid_size and 0 <= nj < self.grid_size
                    and grid[ni, nj] == 0
                    and (ni, nj) not in occupied):
                self.position = (ni, nj)
                return

    def _patrol(self, grid: np.ndarray, occupied: Set[Tuple[int, int]]) -> None:
        if np.random.random() > self.move_probability:
            return

        next_index = self.patrol_index + self.patrol_direction
        if next_index < 0 or next_index >= len(self.patrol_points):
            self.patrol_direction *= -1
            next_index = self.patrol_index + self.patrol_direction

        if 0 <= next_index < len(self.patrol_points):
            target = self.patrol_points[next_index]
            if (0 <= target[0] < self.grid_size and 0 <= target[1] < self.grid_size
                    and grid[target[0], target[1]] == 0
                    and target not in occupied):
                self.position = target
                self.patrol_index = next_index

    def predict_positions(self, steps: int) -> List[Tuple[int, int]]:
        """Предсказание: для patrol — детерминистическое, для random_walk — текущая + соседи."""
        predictions = []
        if self.pattern == MovementPattern.PATROL:
            idx = self.patrol_index
            d = self.patrol_direction
            for _ in range(steps):
                next_idx = idx + d
                if next_idx < 0 or next_idx >= len(self.patrol_points):
                    d *= -1
                    next_idx = idx + d
                if 0 <= next_idx < len(self.patrol_points):
                    idx = next_idx
                predictions.append(self.patrol_points[idx])
        else:
            # Для случайного блуждания предсказываем текущую позицию и ближайших соседей
            for _ in range(steps):
                predictions.append(self.position)
        return predictions


class ObstacleManager:
    """Управляет всеми препятствиями на карте."""

    def __init__(self, grid_size: int, static_ratio: float = 0.2,
                 dynamic_count: int = 5):
        self.grid_size = grid_size
        self.static_ratio = static_ratio
        self.dynamic_count = dynamic_count
        self.obstacles: List[Obstacle] = []

    def generate(self, forbidden_positions: Set[Tuple[int, int]]) -> np.ndarray:
        """Генерирует препятствия и возвращает начальную сетку (только статика)."""
        self.obstacles.clear()
        grid = np.zeros((self.grid_size, self.grid_size))

        # --- Статические ---
        num_static = int(self.grid_size * self.grid_size * self.static_ratio)
        static_positions: Set[Tuple[int, int]] = set()

        while len(static_positions) < num_static:
            x, y = np.random.randint(0, self.grid_size, 2)
            pos = (x, y)
            if pos not in forbidden_positions and pos not in static_positions:
                static_positions.add(pos)

        for pos in static_positions:
            grid[pos] = 1
            self.obstacles.append(StaticObstacle(pos, self.grid_size))

        # --- Динамические ---
        all_occupied = static_positions | forbidden_positions
        dynamic_created = 0

        while dynamic_created < self.dynamic_count:
            x, y = np.random.randint(0, self.grid_size, 2)
            pos = (x, y)
            if pos in all_occupied:
                continue

            pattern = np.random.choice([MovementPattern.RANDOM_WALK, MovementPattern.PATROL])

            if pattern == MovementPattern.PATROL:
                patrol_pts = self._generate_patrol_path(pos, all_occupied)
                obs = DynamicObstacle(pos, self.grid_size, pattern=pattern,
                                      patrol_points=patrol_pts, move_probability=0.4)
            else:
                obs = DynamicObstacle(pos, self.grid_size, pattern=pattern,
                                      move_probability=0.3)

            self.obstacles.append(obs)
            all_occupied.add(pos)
            dynamic_created += 1

        return grid

    def _generate_patrol_path(self, start: Tuple[int, int],
                              occupied: Set[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """Создаёт небольшой маршрут патрулирования из 3-6 точек."""
        path = [start]
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        length = np.random.randint(3, 7)
        current = start

        for _ in range(length - 1):
            np.random.shuffle(directions)
            moved = False
            for di, dj in directions:
                ni, nj = current[0] + di, current[1] + dj
                npos = (ni, nj)
                if (0 <= ni < self.grid_size and 0 <= nj < self.grid_size
                        and npos not in occupied and npos not in path):
                    path.append(npos)
                    current = npos
                    moved = True
                    break
            if not moved:
                break

        return path

    def update_all(self, static_grid: np.ndarray,
                   forbidden: Set[Tuple[int, int]]) -> None:
        """Обновляет позиции всех динамических препятствий."""
        # Собираем текущие позиции статических препятствий + запрещённые
        occupied = set(forbidden)
        for obs in self.obstacles:
            if obs.is_static():
                occupied.add(obs.get_position())

        # Обновляем динамические (по одному, чтобы не наложились друг на друга)
        for obs in self.obstacles:
            if not obs.is_static():
                occupied_for_this = occupied.copy()
                # Добавляем позиции других динамических
                for other in self.obstacles:
                    if other is not obs and not other.is_static():
                        occupied_for_this.add(other.get_position())

                obs.update(static_grid, occupied_for_this)

    def get_static_positions(self) -> Set[Tuple[int, int]]:
        return {obs.get_position() for obs in self.obstacles if obs.is_static()}

    def get_dynamic_positions(self) -> Set[Tuple[int, int]]:
        return {obs.get_position() for obs in self.obstacles if not obs.is_static()}

    def get_dynamic_obstacles(self) -> List[DynamicObstacle]:
        return [obs for obs in self.obstacles if not obs.is_static()]

    def get_all_occupied(self) -> Set[Tuple[int, int]]:
        return {obs.get_position() for obs in self.obstacles}

    def get_dynamic_grid(self) -> np.ndarray:
        """Возвращает сетку, где 1 = динамическое препятствие."""
        grid = np.zeros((self.grid_size, self.grid_size))
        for obs in self.obstacles:
            if not obs.is_static():
                pos = obs.get_position()
                if 0 <= pos[0] < self.grid_size and 0 <= pos[1] < self.grid_size:
                    grid[pos] = 1
        return grid

    def get_combined_grid(self, static_grid: np.ndarray) -> np.ndarray:
        """Статическая сетка + динамические препятствия."""
        combined = static_grid.copy()
        for obs in self.obstacles:
            if not obs.is_static():
                pos = obs.get_position()
                if 0 <= pos[0] < self.grid_size and 0 <= pos[1] < self.grid_size:
                    combined[pos] = 1
        return combined
