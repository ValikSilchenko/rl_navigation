"""
Абстрактный базовый класс для всех планировщиков.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np


class BasePlanner(ABC):
    """
    Базовый класс планировщика.
    Каждый планировщик получает статическую карту, цель и ограничения робота.
    """

    @abstractmethod
    def __init__(
        self,
        static_map: np.ndarray,
        goal: Tuple[float, float],
        robot_limits: Dict[str, float],
    ):
        """
        Args:
            static_map: 2D numpy-массив (0 – свободно, 1 или 2 – препятствие)
            goal: (x, y) в мировых координатах
            robot_limits: dict с ключами 'v_max', 'omega_max', 'accel_max',
                         'alpha_max', 'radius', 'dt', 'cell_size'
        """
        pass

    @abstractmethod
    def plan(self, current_state: Dict) -> Optional[Tuple[float, float]]:
        """
        Вычисляет команду (v, omega) для текущего шага.

        Args:
            current_state: словарь с ключами 'x', 'y', 'theta', 'v', 'omega',
                          'goal_x', 'goal_y'

        Returns:
            (v, omega) или None, если путь не найден.
        """
        pass

    @abstractmethod
    def reset(self, static_map: np.ndarray, goal: Tuple[float, float]):
        """Сброс планировщика при переключении на него."""
        pass
