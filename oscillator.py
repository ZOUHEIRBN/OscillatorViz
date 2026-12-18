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

    def __init__(
        self, m, L, c, omega, g=9.81,
        color="blue", phi=0.0,
        c_ref=1.0, omega_ref=1.0, phi_ref=0.0
    ):

        super().__init__(
            m, L, c, omega,
            g=g, color=color, phi=phi
        )

        # Internal reference oscillator, independent
        # of the position in the sequence.
        self.reference = Oscillator(
            self.m, self.L, c_ref, omega_ref,
            g=g, phi=phi_ref
        )

    # ==========================================
    # AMPLITUDE AND PHASE
    # ==========================================

    @property
    def R(self):
        return self.xp.sqrt(self.A**2 + self.B**2)

    @property
    def phase(self):
        return self.xp.arctan2(self.B, self.A) - self.phi

    @property
    def R_ref(self):
        return self.xp.sqrt(
            self.reference.A**2 + self.reference.B**2
        )

    @property
    def phase_ref(self):
        return (
            self.xp.arctan2(
                self.reference.B,
                self.reference.A
            )
            - self.reference.phi
        )

    # ==========================================
    # REPARAMETERIZATION
    # ==========================================

    @property
    def r_mean(self):
        return (self.r + self.reference.r) / 2

    @property
    def delta_r(self):
        return self.r - self.reference.r

    @property
    def q_mean(self):
        return (self.q + self.reference.q) / 2

    @property
    def delta_q(self):
        return self.q - self.reference.q

    @property
    def R_mean(self):
        return (self.R + self.R_ref) / 2

    @property
    def delta_R(self):
        return self.R - self.R_ref

    @property
    def beta_mean(self):
        return (self.beta + self.reference.beta) / 2

    @property
    def delta_beta(self):
        return self.beta - self.reference.beta

    @property
    def phi_mean(self):
        return (self.phase + self.phase_ref) / 2

    @property
    def delta_phi(self):
        return self.phase - self.phase_ref

    # ==========================================
    # FOUR DELTA COMPONENTS
    # ==========================================

    def _exp_difference(self, mean, deviation, t):

        half = deviation * t / 2

        one = self.xp.ones_like(self.xp.real(half))

        sign = self.xp.where(
            self.xp.real(half) >= 0, one, -one
        )

        return (
            -sign
            * self.xp.exp(mean * t + sign * half)
            * self.xp.expm1(-2 * sign * half)
        )

    def transient_r(self, t, K):

        t = self._time(t)

        if self.alpha == 2 or self.reference.alpha == 2:

            def term(o):
                r = -o.alpha / 2 if o.alpha == 2 else o.r
                return K * self.xp.exp(r * t)

            return self.xp.real(
                term(self) - term(self.reference)
            )

        return self.xp.real(
            K * self._exp_difference(
                self.r_mean, self.delta_r, t
            )
        )

    def transient_q(self, t, C):

        t = self._time(t)

        if self.alpha == 2 or self.reference.alpha == 2:

            def term(o):
                if o.alpha == 2:
                    return C * t * self.xp.exp(-o.alpha * t / 2)

                return C * self.xp.exp(o.q * t)

            return self.xp.real(
                term(self) - term(self.reference)
            )

        return self.xp.real(
            C * self._exp_difference(
                self.q_mean, self.delta_q, t
            )
        )

    def frequency_phase(self, t):

        t = self._time(t)

        u = self.beta_mean * t - self.phi_mean

        v = (
            self.delta_beta * t - self.delta_phi
        ) / 2

        return (
            -2 * self.R_mean
            * self.xp.sin(u)
            * self.xp.sin(v)
        )

    def amplitude(self, t):

        t = self._time(t)

        u = self.beta_mean * t - self.phi_mean

        v = (
            self.delta_beta * t - self.delta_phi
        ) / 2

        return (
            self.delta_R
            * self.xp.cos(u)
            * self.xp.cos(v)
        )

    # ==========================================
    # BEHAVIOR
    # ==========================================

    def delta(self, t, K, C):

        return (
            self.transient_r(t, K)
            + self.transient_q(t, C)
            + self.frequency_phase(t)
            + self.amplitude(t)
        )

    def theta(self, t, K, C):

        # A standalone relative oscillator has
        # no knowledge of its absolute orientation.
        return self.delta(t, K, C)

    # ==========================================
    # SERIALIZATION
    # ==========================================

    def export(self):

        data = super().export()

        data.update({
            "c_ref": self._scalar(self.reference.c),
            "omega_ref": self._scalar(self.reference.omega),
            "phi_ref": self._scalar(self.reference.phi)
        })

        return data