"""
Model Predictive Control (MPC) агент.
Использует обученную модель мира для выбора лучшего действия
(планировщика) путём rollout на горизонте H_mpc.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from config import Config
from world_model import WorldModel


class MPCAgent:
    """
    MPC агент: для каждого возможного действия выполняет rollout
    на обученной модели мира, выбирая действие с максимальной
    суммой дисконтированных предсказанных наград.

    Q(s_t, a) = Σ_{k=1}^{H_mpc} γ^{k-1} r'_{t+k}
    a* = argmax_a Q(s_t, a)
    """

    def __init__(self, config: Config, world_model: WorldModel, device: torch.device):
        self.config = config
        self.world_model = world_model
        self.device = device

        self.horizon = config.mpc.horizon
        self.gamma = config.mpc.gamma
        self.num_actions = config.mpc.num_actions

        # Для epsilon-greedy исследования на ранних стадиях
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

    def select_action(
        self,
        state: np.ndarray,
        explore: bool = True,
    ) -> int:
        """
        Выбирает действие (индекс планировщика) для текущего состояния.

        Args:
            state: нормализованный вектор состояния
            explore: если True, применяется epsilon-greedy

        Returns:
            int — индекс выбранного действия (0..num_actions-1)
        """
        # Epsilon-greedy исследование
        if explore and np.random.random() < self.epsilon:
            action = np.random.randint(0, self.num_actions)
            return action

        # MPC rollout для каждого действия
        q_values = self._compute_q_values(state)

        action = int(np.argmax(q_values))
        return action

    def _compute_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Вычисляет Q(s_t, a) для каждого действия.

        Returns:
            np.ndarray shape (num_actions,) — Q-значения
        """
        self.world_model.rssm.eval()
        q_values = np.zeros(self.num_actions)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

            # Кодируем текущее состояние в (h, z)
            h_init, z_init = self.world_model.encode_state(state_tensor)

            for a in range(self.num_actions):
                h = h_init.clone()
                z_flat = z_init.clone()
                total_reward = 0.0

                action_tensor = torch.LongTensor([a]).to(self.device)

                for k in range(self.horizon):
                    # Предсказываем награду и переходим
                    reward_pred, h, z_flat = self.world_model.predict_reward(
                        h, z_flat, action_tensor
                    )

                    discounted_r = (self.gamma ** k) * reward_pred.item()
                    total_reward += discounted_r

                q_values[a] = total_reward

        return q_values

    def decay_epsilon(self):
        """Уменьшает epsilon для epsilon-greedy."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """Публичный метод для получения Q-значений (для логирования)."""
        return self._compute_q_values(state)
