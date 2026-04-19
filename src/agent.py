from dataclasses import dataclass


@dataclass
class AgentState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0  # поворот
    v: float = 0.0  # линейная скорость
    omega: float = 0.0  # угловая скорость
    radius: float = 0.25

    @property
    def obs_params_count(self):
        return 5 # all params except - radius
