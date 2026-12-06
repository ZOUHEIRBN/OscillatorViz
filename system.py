import numpy as np

class System(list):

    def __init__(self, oscillators=()):
        super().__init__(oscillators)

    def theta(self, t):
        x, y = self.position(t)
        return np.arctan2(x, -y)

    def positions(self, t):
        x, y = np.zeros_like(t, dtype=float), np.zeros_like(t, dtype=float)

        points = [(x, y)]

        for oscillator in self:
            dx, dy = oscillator.position(t)
            x = x + dx
            y = y + dy
            points.append((x, y))

        return points

    def position(self, t):
        return self.positions(t)[-1]

    @property
    def L(self):
        return sum(o.L for o in self)