"""
Кольцевой буфер воспроизведения для хранения переходов.
Поддерживает хранение последовательностей для обучения RSSM.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


class ReplayBuffer:
    """
    Кольцевой буфер для хранения кортежей (s_t, a_t, s_{t+1}, r_{t+1}).
    Также поддерживает извлечение последовательностей фиксированной длины
    для обучения рекуррентной модели мира.
    """

    def __init__(self, capacity: int, state_dim: int, min_size: int = 1000):
        """
        Args:
            capacity: максимальный размер буфера
            state_dim: размерность вектора состояния
            min_size: минимальный размер перед началом семплирования
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.min_size = min_size
        self.size = 0
        self.pos = 0

        # Хранилища
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)

        # Для хранения границ эпизодов
        self.episode_starts: List[int] = []
        self.episode_lengths: List[int] = []
        self._current_episode_start: int = 0
        self._current_episode_length: int = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
        reward: float,
        done: bool,
    ):
        """Добавляет переход в буфер."""
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.next_states[self.pos] = next_state
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        self._current_episode_length += 1

        if done:
            self.episode_starts.append(self._current_episode_start)
            self.episode_lengths.append(self._current_episode_length)
            self._current_episode_start = self.pos
            self._current_episode_length = 0

    def sample_batch(
        self, batch_size: int, device: torch.device = torch.device("cpu")
    ) -> Dict[str, torch.Tensor]:
        """
        Семплирует случайный мини-батч одношаговых переходов.

        Returns:
            dict с ключами 'states', 'actions', 'next_states', 'rewards', 'dones'
        """
        indices = np.random.randint(0, self.size, size=batch_size)

        return {
            "states": torch.FloatTensor(self.states[indices]).to(device),
            "actions": torch.LongTensor(self.actions[indices]).to(device),
            "next_states": torch.FloatTensor(self.next_states[indices]).to(device),
            "rewards": torch.FloatTensor(self.rewards[indices]).to(device),
            "dones": torch.BoolTensor(self.dones[indices]).to(device),
        }

    def sample_sequences(
        self,
        batch_size: int,
        seq_length: int,
        device: torch.device = torch.device("cpu"),
    ) -> Optional[Dict[str, torch.Tensor]]:
        """
        Семплирует батч последовательностей длины seq_length для обучения RSSM.

        Returns:
            dict с ключами 'states', 'actions', 'rewards', 'dones'
            Каждый тензор формы (batch_size, seq_length, ...) или None если невозможно.
        """
        if self.size < seq_length + 1:
            return None

        # Собираем валидные стартовые индексы
        # (такие, что последовательность не пересекает границу буфера и эпизода)
        valid_starts = []
        for i in range(self.size - seq_length):
            actual_idx = i % self.capacity
            # Проверяем, что последовательность не содержит done (кроме последнего)
            valid = True
            for j in range(seq_length - 1):
                idx = (actual_idx + j) % self.capacity
                if self.dones[idx]:
                    valid = False
                    break
            if valid:
                valid_starts.append(actual_idx)

        if len(valid_starts) < batch_size:
            # Если мало валидных последовательностей, используем batch
            return self._fallback_sequence_sample(batch_size, seq_length, device)

        chosen = np.random.choice(valid_starts, size=batch_size, replace=False)

        batch_states = np.zeros(
            (batch_size, seq_length + 1, self.state_dim), dtype=np.float32
        )
        batch_actions = np.zeros((batch_size, seq_length), dtype=np.int64)
        batch_rewards = np.zeros((batch_size, seq_length), dtype=np.float32)
        batch_dones = np.zeros((batch_size, seq_length), dtype=np.bool_)

        for b, start in enumerate(chosen):
            for t in range(seq_length):
                idx = (start + t) % self.capacity
                batch_states[b, t] = self.states[idx]
                batch_actions[b, t] = self.actions[idx]
                batch_rewards[b, t] = self.rewards[idx]
                batch_dones[b, t] = self.dones[idx]
            # Последнее состояние
            idx = (start + seq_length) % self.capacity
            batch_states[b, seq_length] = self.states[idx]

        return {
            "states": torch.FloatTensor(batch_states).to(device),
            "actions": torch.LongTensor(batch_actions).to(device),
            "rewards": torch.FloatTensor(batch_rewards).to(device),
            "dones": torch.BoolTensor(batch_dones).to(device),
        }

    def _fallback_sequence_sample(
        self,
        batch_size: int,
        seq_length: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Запасной вариант семплирования с допущением пересечения эпизодов."""
        starts = np.random.randint(0, max(1, self.size - seq_length), size=batch_size)

        batch_states = np.zeros(
            (batch_size, seq_length + 1, self.state_dim), dtype=np.float32
        )
        batch_actions = np.zeros((batch_size, seq_length), dtype=np.int64)
        batch_rewards = np.zeros((batch_size, seq_length), dtype=np.float32)
        batch_dones = np.zeros((batch_size, seq_length), dtype=np.bool_)

        for b, start in enumerate(starts):
            for t in range(seq_length):
                idx = (start + t) % self.capacity
                batch_states[b, t] = self.states[idx]
                batch_actions[b, t] = self.actions[idx]
                batch_rewards[b, t] = self.rewards[idx]
                batch_dones[b, t] = self.dones[idx]
            idx = (start + seq_length) % self.capacity
            batch_states[b, seq_length] = self.states[idx]

        return {
            "states": torch.FloatTensor(batch_states).to(device),
            "actions": torch.LongTensor(batch_actions).to(device),
            "rewards": torch.FloatTensor(batch_rewards).to(device),
            "dones": torch.BoolTensor(batch_dones).to(device),
        }

    def is_ready(self) -> bool:
        """Буфер содержит достаточно данных для обучения."""
        return self.size >= self.min_size

    def __len__(self) -> int:
        return self.size
