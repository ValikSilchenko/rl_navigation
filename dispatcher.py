"""
Диспетчер планировщиков и механизм безопасности.
Управляет выбором, переключением и вызовом планировщиков,
контролирует качество модели мира.
"""

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import Config
from planners import (
    AStarPlanner,
    DStarLitePlanner,
    RRTStarPlanner,
    DWAPlanner,
    TEBPlanner,
    BasePlanner,
)
from world_model import WorldModel


class Dispatcher:
    """
    Модуль-диспетчер:
    1. Принимает индекс выбранного планировщика от агента.
    2. Переключает планировщик при смене действия (reset).
    3. Вызывает plan() выбранного планировщика.
    4. Если plan() вернул None — активирует DWA как резервный.
    5. Контролирует качество модели мира (скользящее среднее ошибки).
    6. При превышении порога — переходит в безопасный режим (только DWA).
    """

    # Соответствие индексов действий и классов планировщиков
    PLANNER_CLASSES = {
        0: AStarPlanner,  # a₁: A*
        1: DStarLitePlanner,  # a₂: D* Lite
        2: RRTStarPlanner,  # a₃: RRT*
        3: DWAPlanner,  # a₄: DWA
        4: TEBPlanner,  # a₅: TEB
    }

    PLANNER_NAMES = {
        0: "A*",
        1: "D* Lite",
        2: "RRT*",
        3: "DWA",
        4: "TEB",
    }

    DWA_INDEX = 3  # Индекс DWA для резервного режима

    def __init__(self, config: Config, world_model: Optional[WorldModel] = None):
        self.config = config
        self.world_model = world_model
        self.disp_config = config.dispatcher

        # Словарь инстанцированных планировщиков
        self.planners: Dict[int, BasePlanner] = {}
        self.current_action: int = -1
        self.prev_action: int = -1

        # Механизм безопасности
        self.error_history: deque = deque(
            maxlen=self.disp_config.sliding_window
        )
        self.safe_mode: bool = False
        self.safe_mode_steps: int = 0

        # Статистика
        self.fallback_count: int = 0
        self.planner_usage: Dict[int, int] = {i: 0 for i in range(5)}
        self.total_steps: int = 0

    def initialize_planners(
        self,
        static_map: np.ndarray,
        goal: Tuple[float, float],
        robot_limits: Dict[str, float],
    ):
        """
        Инициализирует все планировщики с текущей картой и целью.

        Args:
            static_map: двумерный numpy-массив карты
            goal: (x, y) координаты цели
            robot_limits: dict с ограничениями робота
        """
        self.static_map = static_map.copy()
        self.goal = goal
        self.robot_limits = robot_limits

        for idx, planner_class in self.PLANNER_CLASSES.items():
            self.planners[idx] = planner_class(
                static_map=static_map,
                goal=goal,
                robot_limits=robot_limits,
            )

        self.current_action = -1
        self.prev_action = -1

    def dispatch(
        self,
        action: int,
        current_state: Dict,
    ) -> Tuple[float, float, float]:
        """
        Выполняет диспетчеризацию: выбирает планировщик, получает команду.

        Args:
            action: индекс выбранного планировщика (0..4)
            current_state: словарь состояния робота (ненормализованный)

        Returns:
            (v, omega, penalty) — скорости и дополнительный штраф
        """
        self.total_steps += 1
        penalty = 0.0

        # Проверка безопасного режима
        if self.safe_mode:
            action = self.DWA_INDEX
            self.safe_mode_steps += 1

        # Переключение планировщика
        if action != self.current_action:
            self.prev_action = self.current_action
            self.current_action = action
            if action in self.planners:
                self.planners[action].reset(self.static_map, self.goal)

        # Вызов планировщика
        self.planner_usage[action] = self.planner_usage.get(action, 0) + 1
        result = self.planners[action].plan(current_state)

        if result is None:
            # Планировщик не нашёл путь — резервный DWA
            self.fallback_count += 1
            penalty += self.disp_config.fallback_penalty

            if action != self.DWA_INDEX:
                self.planners[self.DWA_INDEX].reset(self.static_map, self.goal)
                result = self.planners[self.DWA_INDEX].plan(current_state)

            if result is None:
                # Даже DWA не может — аварийная остановка
                result = (0.0, 0.0)

        v, omega = result
        return v, omega, penalty

    def update_safety(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
    ):
        """
        Обновляет механизм безопасности.
        Вычисляет ошибку прогноза модели и управляет безопасным режимом.

        Args:
            state: текущее нормализованное состояние
            action: выполненное действие
            next_state: следующее нормализованное состояние
        """
        if self.world_model is None:
            return

        error = self.world_model.compute_prediction_error(
            state, action, next_state
        )
        self.error_history.append(error)

        # Скользящее среднее
        if len(self.error_history) >= self.disp_config.sliding_window:
            avg_error = np.mean(list(self.error_history))

            if not self.safe_mode and avg_error > self.disp_config.error_threshold:
                self.safe_mode = True
                self.safe_mode_steps = 0
            elif self.safe_mode and avg_error <= self.disp_config.error_threshold:
                self.safe_mode = False

    def get_current_error(self) -> float:
        """Возвращает текущую среднюю ошибку модели."""
        if len(self.error_history) == 0:
            return 0.0
        return float(np.mean(list(self.error_history)))

    def get_stats(self) -> Dict:
        """Возвращает статистику диспетчера."""
        return {
            "safe_mode": self.safe_mode,
            "fallback_count": self.fallback_count,
            "planner_usage": dict(self.planner_usage),
            "avg_model_error": self.get_current_error(),
            "total_steps": self.total_steps,
            "current_planner": self.PLANNER_NAMES.get(
                self.current_action, "None"
            ),
        }

    def reset_stats(self):
        """Сбрасывает статистику для нового эпизода."""
        self.current_action = -1
        self.prev_action = -1
        self.safe_mode_steps = 0
