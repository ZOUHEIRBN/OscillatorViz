import numpy as np

class Oscillator:
    def __init__(self, m, L, c, omega, g=9.81, theta0=0.5, omega0=0.0, color="blue"):
        if m <= 0 or L <= 0 or c <= 0 or g <= 0:
            raise ValueError('m, L, c and g must be positive.')
        self.m = m
        self.L = L
        self.c = c
        self.omega = omega
        self.g = g
        self.theta0 = theta0
        self.omega0 = omega0

        self.Omega = np.sqrt(g / L)
        self.alpha = c / (m * self.Omega)
        self.beta = omega / self.Omega

        self.color = color

        d = (1 - self.beta**2)**2 + (self.alpha*self.beta)**2
        self.A = (1 - self.beta**2) / d
        self.B = self.alpha*self.beta / d
        root = np.sqrt(complex(self.alpha**2 - 4))
        self.r1 = (-self.alpha + root) / 2
        self.r2 = (-self.alpha - root) / 2
        u = self.theta0 - self.A
        v = self.omega0 - self.beta*self.B
        if self.alpha == 2:
            # Repeated-root solution: (K + C*t)*exp(-t)
            self.K = u
            self.C = v + u
        else:
            self.K = (v - self.r2*u) / (self.r1 - self.r2)
            self.C = (self.r1*u - v) / (self.r1 - self.r2)

    def theta(self, t):
        t = np.asarray(t, dtype=float)
        if self.alpha == 2:
            transient = (self.K + self.C*t)*np.exp(-t)
        else:
            transient = self.K*np.exp(self.r1*t) + self.C*np.exp(self.r2*t)
        return np.real(transient) + self.A*np.cos(self.beta*t) + self.B*np.sin(self.beta*t)

    def position(self, t):
        angle = self.theta(t)
        return self.L*np.sin(angle), -self.L*np.cos(angle)