import numpy as np
import torch

class Oscillator:

    xp = np
    EPSILON = 1e-8

    def __init__(self, m, L, c, omega, g=9.81,
                color="blue", phi=0.0):

        if min(m, L, c, g) <= 0:
            raise ValueError("m, L, c and g must be positive.")

        values = (m, L, c, omega, phi)

        # Automatically detect tensor-backed parameters
        reference = next(
            (v for v in values if torch.is_tensor(v)),
            None
        )

        if reference is not None and self.xp is np:

            self.xp = torch

            m, L, c, omega, phi = [
                torch.as_tensor(
                    v,
                    dtype=reference.dtype,
                    device=reference.device
                )
                for v in values
            ]

        self._set_parameter("m", m)
        self._set_parameter("L", L)
        self._set_parameter("c", c)
        self._set_parameter("omega", omega)

        self._set_fixed("phi", phi)

        self.g = g
        self.color = color

    # ==========================================
    # PARAMETER INITIALIZATION
    # ==========================================

    def _set_parameter(self, name, value):

        setattr(
            self, name,
            value if torch.is_tensor(value) else float(value)
        )


    def _set_fixed(self, name, value):
        self._set_parameter(name, value)


    def _time(self, t):

        if self.xp is torch:
            return torch.as_tensor(
                t, dtype=self.m.dtype, device=self.m.device
            )

        return np.asarray(t, dtype=float)

    # ==========================================
    # DERIVED PARAMETERS
    # ==========================================

    @property
    def Omega(self):
        return self.xp.sqrt(self.g / self.L)

    @property
    def alpha(self):
        return self.c / (self.m * self.Omega)

    @property
    def beta(self):
        return self.omega / self.Omega

    @property
    def D(self):
        return (1 - self.beta**2)**2 + \
               (self.alpha * self.beta)**2

    @property
    def A(self):
        return (1 - self.beta**2) / self.D

    @property
    def B(self):
        return self.alpha * self.beta / self.D

    @property
    def discriminant(self):
        return self.alpha**2 - 4 + 1j * self.EPSILON

    @property
    def r(self):
        return (-self.alpha +
                self.xp.sqrt(self.discriminant)) / 2

    @property
    def q(self):
        return (-self.alpha -
                self.xp.sqrt(self.discriminant)) / 2

    # ==========================================
    # BEHAVIOR
    # ==========================================

    def theta(self, t, K, C):

        t = self._time(t)

        if self.alpha == 2:
            transient = (K + C*t) * \
                        self.xp.exp(-self.alpha*t/2)
        else:
            transient = K*self.xp.exp(self.r*t) + \
                        C*self.xp.exp(self.q*t)

        phase = self.beta*t + self.phi

        return (
            self.xp.real(transient)
            + self.A*self.xp.cos(phase)
            + self.B*self.xp.sin(phase)
        )

    def position(self, t, K, C):

        angle = self.theta(t, K, C)

        return (
            self.L * self.xp.sin(angle),
            -self.L * self.xp.cos(angle)
        )

    def forward(self, t, K, C):
        return self.theta(t, K, C)

    # ==========================================
    # SERIALIZATION
    # ==========================================

    @staticmethod
    def _scalar(value):
        if hasattr(value, "detach"):
            return value.detach().cpu().item()
        return float(value)

    def export(self):
        return {
            "m": self._scalar(self.m),
            "L": self._scalar(self.L),
            "c": self._scalar(self.c),
            "omega": self._scalar(self.omega),
            "phi": self._scalar(self.phi),
            "g": self.g,
            "color": self.color
        }

    @classmethod
    def load(cls, data):
        return cls(**data)