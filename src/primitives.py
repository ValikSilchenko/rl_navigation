import math
from dataclasses import dataclass
from typing import Union


@dataclass
class Circle:
    cx: float
    cy: float
    radius: float

    def contains(self, x: float, y: float) -> bool:
        return (x - self.cx) ** 2 + (y - self.cy) ** 2 <= self.radius ** 2

    def distance_to(self, x: float, y: float) -> float:
        d = math.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2) - self.radius
        return max(d, 0.0)

    def intersects_segment(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Проверяет пересечение отрезка с кругом."""
        dx, dy = x2 - x1, y2 - y1
        fx, fy = x1 - self.cx, y1 - self.cy
        a = dx * dx + dy * dy
        b = 2 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - self.radius ** 2

        discriminant = b * b - 4 * a * c
        if discriminant < 0:
            return False

        discriminant = math.sqrt(discriminant)
        t1 = (-b - discriminant) / (2 * a + 1e-12)
        t2 = (-b + discriminant) / (2 * a + 1e-12)

        return (0 <= t1 <= 1) or (0 <= t2 <= 1) or (t1 <= 0 and t2 >= 1)


@dataclass
class Rectangle:
    x: float  # левый нижний угол
    y: float
    width: float
    height: float
    angle: float = 0.0  # угол поворота в радианах

    def _to_local(self, px: float, py: float) -> tuple[float, float]:
        """Переводит точку в локальную систему координат прямоугольника."""
        dx = px - (self.x + self.width / 2)
        dy = py - (self.y + self.height / 2)
        cos_a = math.cos(-self.angle)
        sin_a = math.sin(-self.angle)
        lx = dx * cos_a - dy * sin_a
        ly = dx * sin_a + dy * cos_a
        return lx, ly

    def contains(self, px: float, py: float) -> bool:
        lx, ly = self._to_local(px, py)
        return abs(lx) <= self.width / 2 and abs(ly) <= self.height / 2

    def distance_to(self, px: float, py: float) -> float:
        lx, ly = self._to_local(px, py)
        dx = max(abs(lx) - self.width / 2, 0)
        dy = max(abs(ly) - self.height / 2, 0)
        return math.sqrt(dx * dx + dy * dy)

    def intersects_segment(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Приближённая проверка: сэмплируем точки вдоль отрезка."""
        n_samples = max(int(math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2) / 0.1), 5)
        for i in range(n_samples + 1):
            t = i / n_samples
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            if self.contains(px, py):
                return True
        return False


Shape = Union[Circle, Rectangle]
