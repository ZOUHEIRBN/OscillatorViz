import numpy as np
import torch
from oscillator import Oscillator, RelativeOscillator
from copy import copy

class System:

    xp = np
    oscillator_class = Oscillator
    DEFAULT_PALETTE = "tab10"

    def __init__(self, oscillators=(), K=0.5, C=0.0, g=9.81):

        self.oscillators = self._make_oscillators(oscillators)

        values = [K, C] + [o.L for o in self.oscillators]

        reference = next(
            (v for v in values if torch.is_tensor(v)),
            None
        )

        if reference is not None and self.xp is np:

            self.xp = torch

            K = torch.as_tensor(
                K, dtype=reference.dtype, device=reference.device
            )

            C = torch.as_tensor(
                C, dtype=reference.dtype, device=reference.device
            )

        self._set_parameter("K", K)
        self._set_parameter("C", C)
        self.g = g

    # ==========================================
    # INITIALIZATION
    # ==========================================
    
    def _set_parameter(self, name, value):

        setattr(
            self, name,
            value if torch.is_tensor(value) else float(value)
        )


    def _time(self, t):

        if self.xp is torch:
            return torch.as_tensor(
                t, dtype=self.K.dtype, device=self.K.device
            )

        return np.asarray(t, dtype=float)
    
    def _make_oscillators(self, oscillators):
        return list(oscillators)

    # ==========================================
    # COLLECTION BEHAVIOR
    # ==========================================

    def __len__(self):
        return len(self.oscillators)

    def __getitem__(self, index):
        return self.oscillators[index]

    def __iter__(self):
        return iter(self.oscillators)

    def append(self, oscillator):
        self.oscillators.append(oscillator)

    # ==========================================
    # SYSTEM BEHAVIOR
    # ==========================================

    def angles(self, t):

        t = self._time(t)

        return self.xp.stack([
            o.theta(t, self.K, self.C)
            for o in self
        ])

    def deltas(self, t):

        angles = self.angles(t)

        return self.xp.concatenate([
            angles[:1],
            self.xp.diff(angles, axis=0)
        ], axis=0)

    def positions(self, t):

        t = self._time(t)

        x = self.xp.zeros_like(t)
        y = self.xp.zeros_like(t)

        points = [(x, y)]

        for o in self:

            dx, dy = o.position(t, self.K, self.C)

            x = x + dx
            y = y + dy

            points.append((x, y))

        return points

    def position(self, t):
        return self.positions(t)[-1]

    def theta(self, t, unwrap=True):
        x, y = self.position(t)

        theta = self.xp.arctan2(x, -y)

        if not unwrap or theta.ndim == 0:
            return theta

        if self.xp is np:
            return np.unwrap(theta, axis=-1)

        diff = torch.diff(theta, dim=-1)

        diff = torch.atan2(
            torch.sin(diff),
            torch.cos(diff)
        )

        return torch.cat([
            theta[..., :1],
            theta[..., :1] + torch.cumsum(diff, dim=-1)
        ], dim=-1)

    def rho(self, t):

        x, y = self.position(t)

        return self.xp.hypot(x, y)

    @property
    def L(self):
        return sum(o.L for o in self)

    def forward(self, t):
        return self.position(t)

    # ==========================================
    # SERIALIZATION
    # ==========================================

    def export(self):

        return {
            "K": Oscillator._scalar(self.K),
            "C": Oscillator._scalar(self.C),
            "g": self.g,
            "oscillators": [o.export() for o in self]
        }

    @classmethod
    def load(cls, data):

        return cls(
            [
                cls.oscillator_class.load(o)
                for o in data["oscillators"]
            ],
            K=data["K"],
            C=data["C"],
            g=data.get("g", 9.81)
        )


class RelativeSystem(System):

    oscillator_class = RelativeOscillator
    
    def _make_oscillators(self, oscillators):

        result = []

        for o in oscillators:
            o = copy(o)
            o.system = self
            result.append(o)

        return result


    def append(self, oscillator):

        oscillator = copy(oscillator)
        oscillator.system = self

        self.oscillators.append(oscillator)

    # ==========================================
    # RELATIVE ORIENTATIONS
    # ==========================================

    def deltas(self, t):

        t = self._time(t)

        return self.xp.stack([
            o.delta(t, self.K, self.C)
            for o in self
        ])

    # ==========================================
    # ABSOLUTE ORIENTATIONS
    # ==========================================

    def angles(self, t):

        return self.xp.cumsum(
            self.deltas(t), 0
        )

    # ==========================================
    # SYSTEM GEOMETRY
    # ==========================================

    def positions(self, t):

        t = self._time(t)

        x = self.xp.zeros_like(t)
        y = self.xp.zeros_like(t)

        points = [(x, y)]

        if not len(self):
            return points

        for o, angle in zip(self, self.angles(t)):

            x = x + o.L * self.xp.sin(angle)
            y = y - o.L * self.xp.cos(angle)

            points.append((x, y))

        return points