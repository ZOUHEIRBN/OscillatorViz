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
    

"""Exact Delta2 decomposition with the original Oscillator interface."""
class RelativeOscillator(Oscillator):
    def __init__(self, m, L, c, omega, g=9.81, color="blue", phi=0.0,
                 *, previous=None):
        super().__init__(m, L, c, omega, g=g, color=color, phi=phi)
        self.previous = previous

    @property
    def R(self):
        return self.xp.sqrt(self.A**2 + self.B**2)

    @property
    def phase(self):
        # Original forcing phase is +phi; response is R*cos(beta*t-phase).
        return self.xp.arctan2(self.B, self.A) - self.phi

    def relative_parameters(self):
        """Calculate midpoint/deviation dynamically, retaining autograd."""
        if self.previous is None:
            return None
        p = self.previous
        result = {}
        for name, a, b in (
            ("r", p.r, self.r), ("q", p.q, self.q),
            ("R", p.R, self.R), ("beta", p.beta, self.beta),
            ("phi", p.phase, self.phase),
        ):
            result[name] = (a + b) / 2
            result["delta_" + name] = b - a
        return result

    def _exp_difference(self, mean, deviation, t):
        # Exact scaled form of 2*exp(mean*t)*sinh(deviation*t/2).
        # Avoid overflow from sinh when the final answer is representable.
        half = deviation * t / 2
        one = self.xp.ones_like(self.xp.real(half))
        sign = self.xp.where(self.xp.real(half) >= 0, one, -one)
        return (-sign * self.xp.exp(mean * t + sign * half)
                * self.xp.expm1(-2 * sign * half))

    def _absolute_r(self, t, K):
        if self.alpha == 2:
            return K * self.xp.exp(-self.alpha * t / 2)
        return K * self.xp.exp(self.r * t)

    def _absolute_q(self, t, C):
        if self.alpha == 2:
            return C * t * self.xp.exp(-self.alpha * t / 2)
        return C * self.xp.exp(self.q * t)

    # ==========================================
    # FOUR COMPONENTS OF DELTA
    # ==========================================
    def transient_r(self, t, K):
        t = self._time(t)
        p = self.previous
        if p is None:
            return self.xp.real(self._absolute_r(t, K))
        if self.alpha == 2 or p.alpha == 2:
            return self.xp.real(self._absolute_r(t, K) - p._absolute_r(t, K))
        mean, dev = (self.r + p.r) / 2, self.r - p.r
        return self.xp.real(K * self._exp_difference(mean, dev, t))

    def transient_q(self, t, C):
        t = self._time(t)
        p = self.previous
        if p is None:
            return self.xp.real(self._absolute_q(t, C))
        if self.alpha == 2 or p.alpha == 2:
            return self.xp.real(self._absolute_q(t, C) - p._absolute_q(t, C))
        mean, dev = (self.q + p.q) / 2, self.q - p.q
        return self.xp.real(C * self._exp_difference(mean, dev, t))

    def frequency_phase(self, t):
        t = self._time(t)
        p = self.previous
        if p is None:
            return self.xp.zeros_like(t)
        R = (self.R + p.R) / 2
        u = (self.beta + p.beta) * t / 2 - (self.phase + p.phase) / 2
        v = ((self.beta - p.beta) * t - (self.phase - p.phase)) / 2
        return -2 * R * self.xp.sin(u) * self.xp.sin(v)

    def amplitude(self, t):
        t = self._time(t)
        p = self.previous
        if p is None:
            # Delta_1 is Theta_1: its steady component belongs to the anchor.
            return self.R * self.xp.cos(self.beta * t - self.phase)
        u = (self.beta + p.beta) * t / 2 - (self.phase + p.phase) / 2
        v = ((self.beta - p.beta) * t - (self.phase - p.phase)) / 2
        return (self.R - p.R) * self.xp.cos(u) * self.xp.cos(v)

    def delta(self, t, K, C):
        return (self.transient_r(t, K) + self.transient_q(t, C)
                + self.frequency_phase(t) + self.amplitude(t))

    def theta(self, t, K, C):
        """Absolute orientation is the cumulative sum of relative angles."""
        chain = []
        current = self
        while current is not None:
            chain.append(current)
            current = current.previous
        angle = chain[-1].delta(t, K, C)
        for oscillator in reversed(chain[:-1]):
            angle = angle + oscillator.delta(t, K, C)
        return angle

    # position() and forward() inherit the original interface and call theta().
    # export()/load() inherit the original schema. RelativeSystem restores links.
