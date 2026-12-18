import torch
from torch import nn

from system import System
from .oscillator import TrainableOscillator


class TrainableSystem(System, nn.Module):

    xp = torch
    oscillator_class = TrainableOscillator

    def __init__(self, *args, coordinates="cartesian", **kwargs):
        nn.Module.__init__(self)
        System.__init__(self, *args, **kwargs)

        if coordinates not in ("cartesian", "polar", "spherical"):
            raise ValueError("Invalid coordinate system.")

        self.coordinates = coordinates

    def _make_oscillators(self, oscillators):

        return nn.ModuleList([
            o if isinstance(o, TrainableOscillator)
            else TrainableOscillator.load(o.export())
            for o in oscillators
        ])

    def _set_parameter(self, name, value):

        setattr(
            self,
            name,
            nn.Parameter(
                torch.tensor(value, dtype=torch.float64)
            )
        )

    def _time(self, t):

        return torch.as_tensor(
            t,
            dtype=self.K.dtype,
            device=self.K.device
        )

    def append(self, oscillator):

        if not isinstance(oscillator, TrainableOscillator):
            oscillator = TrainableOscillator.load(
                oscillator.export()
            )

        self.oscillators.append(oscillator)

    def forward(self, t):
        x, y = self.position(t)

        if self.coordinates == "cartesian":
            return x, y

        rho = torch.hypot(x, y)
        theta = torch.atan2(x, -y)

        if self.coordinates == "polar":
            return rho, theta

        if self.coordinates == "spherical":
            inclination = torch.full_like(rho, torch.pi / 2)
            return rho, theta, inclination