"""
Модель мира на основе RSSM (Recurrent State-Space Model) из DreamerV3.
Включает GRU-ячейку, дискретную латентную переменную с Gumbel-Softmax,
априорное и апостериорное распределения, выходные головы для состояния и
вознаграждения.
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical

from config import Config


class RSSSMPrior(nn.Module):
    """
    Априорное распределение p(z_t | h_t).
    Принимает детерминированное скрытое состояние GRU и выдаёт логиты
    для дискретной латентной переменной.
    """

    def __init__(self, hidden_size: int, z_categories: int, z_classes: int,
                 fc_hidden: int):
        super().__init__()
        self.z_categories = z_categories
        self.z_classes = z_classes
        self.net = nn.Sequential(
            nn.Linear(hidden_size, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, z_categories * z_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (batch, hidden_size)
        Returns:
            logits: (batch, z_categories, z_classes)
        """
        out = self.net(h)
        return out.view(-1, self.z_categories, self.z_classes)


class RSSMPosterior(nn.Module):
    """
    Апостериорное распределение q(z_t | h_t, s_t).
    Принимает h_t и текущее реальное состояние, выдаёт логиты.
    """

    def __init__(self, hidden_size: int, state_dim: int,
                 z_categories: int, z_classes: int, fc_hidden: int):
        super().__init__()
        self.z_categories = z_categories
        self.z_classes = z_classes
        self.net = nn.Sequential(
            nn.Linear(hidden_size + state_dim, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, z_categories * z_classes),
        )

    def forward(self, h: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (batch, hidden_size)
            s: (batch, state_dim)
        Returns:
            logits: (batch, z_categories, z_classes)
        """
        inp = torch.cat([h, s], dim=-1)
        out = self.net(inp)
        return out.view(-1, self.z_categories, self.z_classes)


class StateDecoder(nn.Module):
    """
    Декодер состояния. Предсказывает следующее состояние из (h_t, z_t).

    Для непрерывных компонент — предсказывает μ и log σ².
    Для бинарных компонент (сетка занятости) — предсказывает логиты.
    """

    def __init__(
        self,
        hidden_size: int,
        z_dim: int,  # z_categories * z_classes
        state_dim: int,
        n_continuous: int,
        n_binary: int,
        fc_hidden: int,
    ):
        super().__init__()
        self.n_continuous = n_continuous
        self.n_binary = n_binary
        self.state_dim = state_dim

        input_dim = hidden_size + z_dim

        # Непрерывная голова: предсказываем μ и log σ² для каждой компоненты
        self.continuous_net = nn.Sequential(
            nn.Linear(input_dim, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.ELU(),
        )
        self.continuous_mu = nn.Linear(fc_hidden, n_continuous)
        self.continuous_logvar = nn.Linear(fc_hidden, n_continuous)

        # Бинарная голова: логиты для бинарных компонент
        self.binary_net = nn.Sequential(
            nn.Linear(input_dim, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, n_binary),
        )

    def forward(
        self, h: torch.Tensor, z_flat: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict с ключами:
                'cont_mu': (batch, n_continuous)
                'cont_logvar': (batch, n_continuous)
                'bin_logits': (batch, n_binary)
                'state_pred': (batch, state_dim) — собранное предсказание
        """
        inp = torch.cat([h, z_flat], dim=-1)

        # Непрерывные
        cont_feat = self.continuous_net(inp)
        cont_mu = self.continuous_mu(cont_feat)
        cont_logvar = self.continuous_logvar(cont_feat)

        # Бинарные
        bin_logits = self.binary_net(inp)

        # Собираем полное предсказание состояния
        # Непрерывные: используем mu как точечную оценку
        # Бинарные: sigmoid(logits) -> map to [-1, 1]
        bin_probs = torch.sigmoid(bin_logits)
        bin_normalized = bin_probs * 2.0 - 1.0  # [0,1] -> [-1, 1]

        state_pred = torch.cat([cont_mu, bin_normalized], dim=-1)

        return {
            "cont_mu": cont_mu,
            "cont_logvar": cont_logvar,
            "bin_logits": bin_logits,
            "state_pred": state_pred,
        }


class RewardDecoder(nn.Module):
    """Декодер вознаграждения. Предсказывает скаляр r' из (h_t, z_t)."""

    def __init__(self, hidden_size: int, z_dim: int, fc_hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size + z_dim, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, fc_hidden),
            nn.ELU(),
            nn.Linear(fc_hidden, 1),
        )

    def forward(self, h: torch.Tensor, z_flat: torch.Tensor) -> torch.Tensor:
        """Returns: (batch, 1)"""
        inp = torch.cat([h, z_flat], dim=-1)
        return self.net(inp)


class RSSM(nn.Module):
    """
    Recurrent State-Space Model (RSSM) из DreamerV3.

    Компоненты:
    - GRU ячейка для детерминированного состояния h_t
    - Prior network p(z_t | h_t)
    - Posterior network q(z_t | h_t, s_t)
    - State decoder
    - Reward decoder

    Дискретная латентная переменная z_t моделируется как набор
    z_categories независимых категориальных распределений по z_classes.
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        wm = config.world_model

        self.state_dim = config.state_dim
        self.hidden_size = wm.hidden_size
        self.z_categories = wm.z_categories
        self.z_classes = wm.z_classes
        self.z_dim = wm.z_categories * wm.z_classes
        self.num_actions = config.mpc.num_actions
        self.fc_hidden = wm.fc_hidden

        # Индексы непрерывных и бинарных компонент состояния
        n = config.environment.local_grid_size
        m = config.environment.n_dynamic_objects
        # Непрерывные: pos(3) + vel(2) + goal(3) + dynamic_obj(4*m) = 8 + 4m
        self.n_continuous = 3 + 2 + 3 + 4 * m
        # Бинарные: n*n (локальная сетка)
        self.n_binary = n * n
        # Индексы разделения в векторе состояния
        self.cont_end = 3 + 2 + 3  # = 8
        self.bin_start = self.cont_end
        self.bin_end = self.cont_end + self.n_binary
        # Остальные — динамические объекты (непрерывные)
        # Общий порядок: [pos(3), vel(2), goal(3), grid(n*n), dyn_obj(4*m)]
        # Переупорядочим для decoder: сначала все непрерывные, потом бинарные
        # Но в исходном векторе: [cont1(8), bin(n*n), cont2(4*m)]
        # Для декодера объединяем: cont = 8+4*m, bin = n*n

        # GRU вход: z_t-1 (flattened) + action one-hot
        gru_input_dim = self.z_dim + self.num_actions
        self.gru = nn.GRUCell(gru_input_dim, self.hidden_size)

        # Prior и Posterior
        self.prior = RSSSMPrior(
            self.hidden_size, self.z_categories, self.z_classes, self.fc_hidden
        )
        self.posterior = RSSMPosterior(
            self.hidden_size, self.state_dim, self.z_categories,
            self.z_classes, self.fc_hidden
        )

        # Декодеры
        self.state_decoder = StateDecoder(
            self.hidden_size, self.z_dim, self.state_dim,
            self.n_continuous, self.n_binary, self.fc_hidden
        )
        self.reward_decoder = RewardDecoder(
            self.hidden_size, self.z_dim, self.fc_hidden
        )

        # Температура Gumbel-Softmax
        self.gumbel_tau = wm.gumbel_tau
        self.gumbel_tau_min = wm.gumbel_tau_min
        self.gumbel_tau_decay = wm.gumbel_tau_decay

    def initial_state(self, batch_size: int, device: torch.device) -> Dict[str, torch.Tensor]:
        """
        Возвращает начальные h_0 и z_0 для батча.

        Returns:
            dict с ключами 'h' и 'z_flat'
        """
        h = torch.zeros(batch_size, self.hidden_size, device=device)
        z_flat = torch.zeros(batch_size, self.z_dim, device=device)
        return {"h": h, "z_flat": z_flat}

    def observe_step(
        self,
        prev_h: torch.Tensor,
        prev_z_flat: torch.Tensor,
        prev_action: torch.Tensor,
        current_state: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Один шаг наблюдения: вычисляет h_t, prior и posterior z_t.
        Используется при обучении (когда доступно реальное состояние).

        Args:
            prev_h: (batch, hidden_size) — предыдущее скрытое состояние GRU
            prev_z_flat: (batch, z_dim) — предыдущая латентная переменная (flat)
            prev_action: (batch,) — предыдущее действие (индекс)
            current_state: (batch, state_dim) — текущее реальное состояние

        Returns:
            dict с ключами:
                'h': (batch, hidden_size)
                'prior_logits': (batch, z_categories, z_classes)
                'posterior_logits': (batch, z_categories, z_classes)
                'z_flat': (batch, z_dim) — сэмпл из posterior
                'z_onehot': (batch, z_categories, z_classes)
        """
        batch_size = prev_h.shape[0]
        device = prev_h.device

        # One-hot кодировка действия
        action_onehot = F.one_hot(
            prev_action.long(), num_classes=self.num_actions
        ).float()  # (batch, num_actions)

        # Вход GRU: конкатенация z_{t-1} и a_{t-1}
        gru_input = torch.cat([prev_z_flat, action_onehot], dim=-1)

        # Детерминированное скрытое состояние
        h = self.gru(gru_input, prev_h)  # (batch, hidden_size)

        # Априорное распределение
        prior_logits = self.prior(h)  # (batch, z_categories, z_classes)

        # Апостериорное распределение
        posterior_logits = self.posterior(h, current_state)

        # Сэмплирование z из posterior с Gumbel-Softmax
        z_onehot = self._gumbel_softmax_sample(posterior_logits)
        z_flat = z_onehot.view(batch_size, -1)  # (batch, z_dim)

        return {
            "h": h,
            "prior_logits": prior_logits,
            "posterior_logits": posterior_logits,
            "z_flat": z_flat,
            "z_onehot": z_onehot,
        }

    def imagine_step(
        self,
        prev_h: torch.Tensor,
        prev_z_flat: torch.Tensor,
        action: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Один шаг воображения: предсказывает h_t и z_t из prior.
        Используется при MPC (без доступа к реальному состоянию).

        Args:
            prev_h: (batch, hidden_size)
            prev_z_flat: (batch, z_dim)
            action: (batch,) — действие (индекс)

        Returns:
            dict с ключами 'h', 'z_flat', 'prior_logits'
        """
        batch_size = prev_h.shape[0]
        device = prev_h.device

        action_onehot = F.one_hot(
            action.long(), num_classes=self.num_actions
        ).float()

        gru_input = torch.cat([prev_z_flat, action_onehot], dim=-1)
        h = self.gru(gru_input, prev_h)

        prior_logits = self.prior(h)

        # Сэмплирование из prior
        z_onehot = self._gumbel_softmax_sample(prior_logits)
        z_flat = z_onehot.view(batch_size, -1)

        return {
            "h": h,
            "z_flat": z_flat,
            "prior_logits": prior_logits,
        }

    def decode(
        self, h: torch.Tensor, z_flat: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Декодирует предсказание состояния и вознаграждения.

        Args:
            h: (batch, hidden_size)
            z_flat: (batch, z_dim)

        Returns:
            dict с ключами от state_decoder + 'reward_pred'
        """
        state_out = self.state_decoder(h, z_flat)
        reward_pred = self.reward_decoder(h, z_flat)  # (batch, 1)
        state_out["reward_pred"] = reward_pred.squeeze(-1)  # (batch,)
        return state_out

    def _gumbel_softmax_sample(
        self, logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Семплирование с Gumbel-Softmax (Straight-Through).

        Args:
            logits: (batch, z_categories, z_classes)

        Returns:
            one-hot samples: (batch, z_categories, z_classes)
        """
        batch_size = logits.shape[0]
        # Применяем Gumbel-Softmax к каждой категории
        # Reshape: (batch * z_categories, z_classes)
        flat_logits = logits.view(-1, self.z_classes)

        # Straight-through Gumbel-Softmax
        soft = F.gumbel_softmax(flat_logits, tau=self.gumbel_tau, hard=True)

        return soft.view(batch_size, self.z_categories, self.z_classes)

    def decay_temperature(self):
        """Уменьшает температуру Gumbel-Softmax."""
        self.gumbel_tau = max(
            self.gumbel_tau_min,
            self.gumbel_tau * self.gumbel_tau_decay
        )


class WorldModel:
    """
    Обёртка над RSSM для обучения и инференса.
    Управляет оптимизатором, вычисляет функции потерь.
    """

    def __init__(self, config: Config, device: torch.device):
        self.config = config
        self.device = device
        self.wm_config = config.world_model

        self.rssm = RSSM(config).to(device)
        self.optimizer = torch.optim.Adam(
            self.rssm.parameters(), lr=self.wm_config.learning_rate
        )

        # Индексы разделения непрерывных и бинарных компонент
        n = config.environment.local_grid_size
        m = config.environment.n_dynamic_objects
        self.cont_indices_1 = list(range(0, 8))  # pos(3)+vel(2)+goal(3)
        self.bin_indices = list(range(8, 8 + n * n))
        self.cont_indices_2 = list(range(8 + n * n, 8 + n * n + 4 * m))
        self.cont_indices = self.cont_indices_1 + self.cont_indices_2
        self.n_continuous = len(self.cont_indices)
        self.n_binary = n * n

        # Нормирующие множители для потерь (начальные значения)
        self.alpha_cont = 1.0
        self.alpha_bin = 1.0

        # Счётчик обновлений
        self.update_count = 0

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Один шаг обучения модели мира.

        Args:
            batch: dict с ключами 'states', 'actions', 'rewards', 'dones'
                   states: (batch, seq_len+1, state_dim)
                   actions: (batch, seq_len)
                   rewards: (batch, seq_len)
                   dones: (batch, seq_len)

        Returns:
            dict с метриками потерь
        """
        self.rssm.train()

        states = batch["states"]  # (B, T+1, S)
        actions = batch["actions"]  # (B, T)
        rewards = batch["rewards"]  # (B, T)
        dones = batch["dones"]  # (B, T)

        B, T = actions.shape
        device = states.device

        # Инициализация скрытых состояний
        init = self.rssm.initial_state(B, device)
        h = init["h"]
        z_flat = init["z_flat"]

        total_step_loss = 0.0
        total_rollout_loss = 0.0
        total_kl_loss = 0.0
        total_reward_loss = 0.0

        # Прямой проход по последовательности
        all_h = []
        all_z_flat = []
        all_prior_logits = []
        all_posterior_logits = []

        for t in range(T):
            if t == 0:
                prev_action = torch.zeros(B, dtype=torch.long, device=device)
            else:
                prev_action = actions[:, t - 1]

            obs_out = self.rssm.observe_step(
                h, z_flat, prev_action, states[:, t]
            )

            h = obs_out["h"]
            z_flat = obs_out["z_flat"]
            all_h.append(h)
            all_z_flat.append(z_flat)
            all_prior_logits.append(obs_out["prior_logits"])
            all_posterior_logits.append(obs_out["posterior_logits"])

            # Декодирование
            decoded = self.rssm.decode(h, z_flat)

            # --- Одношаговая потеря L_step ---
            target_state = states[:, t + 1] if t + 1 <= T else states[:, t]
            state_loss = self._state_loss(decoded, target_state)
            reward_loss = F.mse_loss(decoded["reward_pred"], rewards[:, t])

            step_loss = state_loss + self.wm_config.lambda_reward * reward_loss
            total_step_loss += step_loss
            total_reward_loss += reward_loss.item()

            # --- KL дивергенция между posterior и prior ---
            kl = self._kl_divergence(
                obs_out["posterior_logits"], obs_out["prior_logits"]
            )
            total_kl_loss += kl

        # --- Многошаговая потеря L_rollout ---
        # Запускаем imagination rollout из случайного шага
        H = min(self.wm_config.rollout_horizon, T - 1)
        if H > 0 and T > 1:
            rollout_start = np.random.randint(0, max(1, T - H))
            rollout_h = all_h[rollout_start].detach()
            rollout_z = all_z_flat[rollout_start].detach()

            for k in range(H):
                t_idx = rollout_start + k
                if t_idx >= T:
                    break

                act = actions[:, t_idx]
                imagine_out = self.rssm.imagine_step(rollout_h, rollout_z, act)
                rollout_h = imagine_out["h"]
                rollout_z = imagine_out["z_flat"]

                # Декодируем предсказание
                decoded = self.rssm.decode(rollout_h, rollout_z)

                # Целевое состояние
                target_idx = min(t_idx + 1, T)
                target_state = states[:, target_idx]

                rollout_state_loss = self._state_loss(decoded, target_state)
                gamma_k = self.wm_config.gamma_m ** k
                total_rollout_loss += gamma_k * rollout_state_loss

            total_rollout_loss /= max(H, 1)

        # Полная потеря
        total_loss = (
                total_step_loss / T +
                self.wm_config.beta_rollout * total_rollout_loss +
                0.1 * total_kl_loss / T  # Вес KL для регуляризации
        )

        # Обратное распространение
        self.optimizer.zero_grad()
        total_loss.backward()
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.rssm.parameters(), max_norm=100.0)
        self.optimizer.step()

        # Уменьшение температуры
        self.rssm.decay_temperature()
        self.update_count += 1

        metrics = {
            "total_loss": total_loss.item(),
            "step_loss": (total_step_loss / T).item(),
            "rollout_loss": total_rollout_loss.item() if isinstance(
                total_rollout_loss, torch.Tensor
            ) else total_rollout_loss,
            "kl_loss": (total_kl_loss / T).item() if isinstance(
                total_kl_loss, torch.Tensor
            ) else total_kl_loss,
            "reward_loss": total_reward_loss / T,
            "gumbel_tau": self.rssm.gumbel_tau,
        }
        return metrics

    def _state_loss(
        self, decoded: Dict[str, torch.Tensor], target: torch.Tensor
    ) -> torch.Tensor:
        """
        Вычисляет ошибку предсказания состояния.

        L_s = Σ_cont α_i (s_i - s'_i)² + Σ_bin α_j BCE(s_j, s'_j)
        """
        # Извлечь непрерывные компоненты из целевого вектора
        target_cont = torch.cat([
            target[:, self.cont_indices_1[0]:self.cont_indices_1[-1] + 1],
            target[:, self.cont_indices_2[0]:self.cont_indices_2[-1] + 1]
            if self.cont_indices_2 else torch.zeros(target.shape[0], 0,
                                                    device=target.device)
        ], dim=-1)

        # Бинарные компоненты ([-1, 1] -> [0, 1])
        target_bin = target[:, self.bin_indices[0]:self.bin_indices[-1] + 1]
        target_bin_01 = (target_bin + 1.0) / 2.0  # [-1,1] -> [0,1]
        target_bin_01 = torch.clamp(target_bin_01, 0.0, 1.0)

        # Непрерывная потеря (MSE)
        cont_loss = self.alpha_cont * F.mse_loss(
            decoded["cont_mu"], target_cont
        )

        # Бинарная потеря (BCE)
        bin_loss = self.alpha_bin * F.binary_cross_entropy_with_logits(
            decoded["bin_logits"], target_bin_01
        )

        return cont_loss + bin_loss

    def _kl_divergence(
        self,
        posterior_logits: torch.Tensor,
        prior_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        KL дивергенция между апостериорным и априорным распределениями.
        Для дискретных категориальных распределений.

        KL(q || p) = Σ q(z) log(q(z) / p(z))
        """
        q = F.softmax(posterior_logits, dim=-1)  # (B, categories, classes)
        log_q = F.log_softmax(posterior_logits, dim=-1)
        log_p = F.log_softmax(prior_logits, dim=-1)

        # KL для каждой категории, затем сумма
        kl = (q * (log_q - log_p)).sum(dim=-1)  # (B, categories)
        kl = kl.sum(dim=-1).mean()  # Среднее по батчу

        return kl

    def compute_prediction_error(
        self,
        state: np.ndarray,
        action: int,
        next_state: np.ndarray,
    ) -> float:
        """
        Вычисляет ошибку прогноза модели на одном переходе.
        Используется диспетчером для контроля качества.

        Returns:
            скалярная ошибка (MSE по всему вектору)
        """
        self.rssm.eval()
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            a = torch.LongTensor([action]).to(self.device)
            ns = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)

            init = self.rssm.initial_state(1, self.device)
            # Наблюдаем текущее состояние
            obs_out = self.rssm.observe_step(
                init["h"], init["z_flat"],
                torch.zeros(1, dtype=torch.long, device=self.device),
                s
            )
            # Воображаем один шаг
            imagine_out = self.rssm.imagine_step(
                obs_out["h"], obs_out["z_flat"], a
            )
            decoded = self.rssm.decode(imagine_out["h"], imagine_out["z_flat"])

            pred = decoded["state_pred"]
            error = F.mse_loss(pred, ns).item()

        return error

    def predict_reward(
        self,
        h: torch.Tensor,
        z_flat: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Один шаг imagination + decode для MPC.

        Returns:
            (reward_pred, new_h, new_z_flat)
        """
        imagine_out = self.rssm.imagine_step(h, z_flat, action)
        decoded = self.rssm.decode(imagine_out["h"], imagine_out["z_flat"])
        return decoded["reward_pred"], imagine_out["h"], imagine_out["z_flat"]

    def encode_state(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Кодирует состояние в (h, z_flat) используя posterior.

        Args:
            state: (batch, state_dim)
        Returns:
            (h, z_flat)
        """
        B = state.shape[0]
        init = self.rssm.initial_state(B, state.device)
        obs_out = self.rssm.observe_step(
            init["h"], init["z_flat"],
            torch.zeros(B, dtype=torch.long, device=state.device),
            state
        )
        return obs_out["h"], obs_out["z_flat"]

    def save(self, path: str):
        """Сохраняет параметры модели."""
        torch.save({
            "rssm_state_dict": self.rssm.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "gumbel_tau": self.rssm.gumbel_tau,
        }, path)

    def load(self, path: str):
        """Загружает параметры модели."""
        checkpoint = torch.load(path, map_location=self.device)
        self.rssm.load_state_dict(checkpoint["rssm_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.update_count = checkpoint["update_count"]
        self.rssm.gumbel_tau = checkpoint["gumbel_tau"]
        print(f"[INFO] Loaded model from \"{path}\"")
