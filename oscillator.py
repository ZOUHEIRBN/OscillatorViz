import numpy as np
import torch

class Oscillator:

    xp = np
    EPSILON = 1e-8
    g = 9.81

    def __init__(self, m, L, c, omega,
                color="blue", phi=0.0):

        if min(m, L, c) <= 0:
            raise ValueError("m, L and c must be positive.")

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
            "color": self.color
        }

    @classmethod
    def load(cls, data):
        return cls(**data)
    

"""Exact Delta2 decomposition with the original Oscillator interface."""
class RelativeOscillator:

    xp = np

    PARAMETERS = (
        "L",
        "r", "delta_r",
        "q", "delta_q",
        "R", "delta_R",
        "beta", "delta_beta",
        "phi", "delta_phi"
    )

    def __init__(
        self,
        L,
        r, delta_r,
        q, delta_q,
        R, delta_R,
        beta, delta_beta,
        phi, delta_phi,
        color="blue"
    ):

        values = (
            L,
            r, delta_r,
            q, delta_q,
            R, delta_R,
            beta, delta_beta,
            phi, delta_phi
        )

        reference = next(
            (v for v in values if torch.is_tensor(v)),
            None
        )

        if reference is not None:

            self.xp = torch

            values = tuple(
                torch.as_tensor(
                    v,
                    dtype=reference.dtype,
                    device=reference.device
                )
                for v in values
            )

        for name, value in zip(self.PARAMETERS, values):
            self._set_parameter(name, value)

        if self.L <= 0:
            raise ValueError("L must be positive.")

        self.color = color

    @property
    def m(self):
        return 1

    @property
    def Omega(self):
        return self.xp.sqrt(self.system.g / self.L)

    @property
    def omega(self):
        return self.beta * self.Omega

    @property
    def delta_omega(self):
        return self.delta_beta * self.Omega

    # ==========================================
    # PARAMETER INITIALIZATION
    # ==========================================

    def _set_parameter(self, name, value):

        setattr(
            self,
            name,
            value if torch.is_tensor(value) else float(value)
        )

    def _time(self, t):

        if self.xp is torch:

            return torch.as_tensor(
                t,
                dtype=self.L.dtype,
                device=self.L.device
            )

        return np.asarray(t, dtype=float)

    # ==========================================
    # FOUR INDEPENDENT COMPONENTS
    # ==========================================

    def deviation(self, name):
        return (
            abs(getattr(self, name))
            * getattr(self, f"delta_{name}")
        )

    def _exp_difference(self, mean, deviation, t):

        half = deviation * t / 2

        one = self.xp.ones_like(half)

        sign = self.xp.where(
            half >= 0, one, -one
        )

        return (
            -sign
            * self.xp.exp(mean * t + sign * half)
            * self.xp.expm1(-2 * sign * half)
        )

    def transient_r(self, t, K):

        t = self._time(t)

        return K * self._exp_difference(
            self.r, self.deviation("r"), t
        )


    def transient_q(self, t, C):

        t = self._time(t)

        return C * self._exp_difference(
            self.q, self.deviation("q"), t
        )


    def frequency_phase(self, t):

        t = self._time(t)

        u = self.beta * t - self.phi

        v = (
            self.deviation("beta") * t
            - self.deviation("phi")
        ) / 2

        return -2 * self.R * self.xp.sin(u) * self.xp.sin(v)


    def amplitude(self, t):

        t = self._time(t)

        u = self.beta * t - self.phi

        v = (
            self.deviation("beta") * t
            - self.deviation("phi")
        ) / 2

        return (
            self.deviation("R")
            * self.xp.cos(u)
            * self.xp.cos(v)
        )

    # ==========================================
    # RELATIVE ANGULAR DISPLACEMENT
    # ==========================================

    def delta(self, t, K, C):

        return (
            self.transient_r(t, K)
            + self.transient_q(t, C)
            + self.frequency_phase(t)
            + self.amplitude(t)
        )

    def theta(self, t, K, C):

        # Standalone orientation relative to the origin.
        return self.delta(t, K, C)

    def position(self, t, K, C):

        angle = self.delta(t, K, C)

        return (
            self.L * self.xp.sin(angle),
            -self.L * self.xp.cos(angle)
        )

    def forward(self, t, K, C):

        return self.delta(t, K, C)

    # ==========================================
    # SERIALIZATION
    # ==========================================

    @staticmethod
    def _scalar(value):

        if torch.is_tensor(value):
            return value.detach().cpu().item()

        return float(value)

    def export(self):

        data = {
            name: self._scalar(getattr(self, name))
            for name in self.PARAMETERS
        }

        data["color"] = self.color

        return data

    @classmethod
    def load(cls, data):

        return cls(**data)