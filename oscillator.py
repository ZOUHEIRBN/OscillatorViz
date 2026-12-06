import numpy as np

class Oscillator:

    def __init__(self, m, L, c, omega, g=9.81, color="blue"):

        if m <= 0 or L <= 0 or c <= 0 or g <= 0:
            raise ValueError("m, L, c and g must be positive.")

        # Physical properties
        self.m = m
        self.L = L
        self.c = c
        self.omega = omega

        # Normalized parameters
        self.Omega = np.sqrt(g / L)
        self.alpha = c / (m * self.Omega)
        self.beta = omega / self.Omega

        # Particular solution coefficients
        d = (1 - self.beta**2)**2 + (self.alpha*self.beta)**2

        self.A = (1 - self.beta**2) / d
        self.B = self.alpha*self.beta / d

        # Characteristic roots
        root = np.sqrt(complex(self.alpha**2 - 4))

        self.r1 = (-self.alpha + root) / 2
        self.r2 = (-self.alpha - root) / 2

        # Visual properties
        self.color = color

    def export(self):
        return {
            "m": self.m,
            "L": self.L,
            "c": self.c,
            "omega": self.omega,
            "color": self.color
        }

    @staticmethod
    def load(data):
        return Oscillator(**data)

    def theta(self, t, K, C):

        t = np.asarray(t, dtype=float)

        if self.alpha == 2:
            transient = (K + C*t)*np.exp(-t)
        else:
            transient = K*np.exp(self.r1*t) + C*np.exp(self.r2*t)

        return (
            np.real(transient)
            + self.A*np.cos(self.beta*t)
            + self.B*np.sin(self.beta*t)
        )

    def position(self, t, K, C):

        angle = self.theta(t, K, C)

        return self.L*np.sin(angle), -self.L*np.cos(angle)