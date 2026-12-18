import torch
from torch import nn
from oscillator import Oscillator


class TrainableOscillator(Oscillator, nn.Module):

    xp = torch

    def __init__(self, *args, **kwargs):

        nn.Module.__init__(self)
        Oscillator.__init__(self, *args, **kwargs)

    def _set_parameter(self, name, value):

        setattr(
            self,
            name,
            nn.Parameter(
                torch.tensor(value, dtype=torch.float64)
            )
        )

    def _set_fixed(self, name, value):

        self.register_buffer(
            name,
            torch.tensor(value, dtype=torch.float64)
        )

    def _time(self, t):

        return torch.as_tensor(
            t,
            dtype=self.m.dtype,
            device=self.m.device
        )