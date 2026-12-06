import numpy as np

class System(list):

    def __init__(self, oscillators=(), K=0.5, C=0.0):

        super().__init__(oscillators)

        self.K = K
        self.C = C

    def theta(self, t):

        x, y = self.position(t)

        return np.arctan2(x, -y)

    def positions(self, t):

        x = np.zeros_like(t, dtype=float)
        y = np.zeros_like(t, dtype=float)

        points = [(x, y)]

        for oscillator in self:

            dx, dy = oscillator.position(t, self.K, self.C)

            x = x + dx
            y = y + dy

            points.append((x, y))

        return points

    def position(self, t):

        return self.positions(t)[-1]

    @property
    def L(self):

        return sum(o.L for o in self)