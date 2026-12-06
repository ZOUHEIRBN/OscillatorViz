from oscillator import Oscillator
from system import System
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def simulate(system, N=1000, dt=0.02):

    if len(system) == 0:
        raise ValueError("The system is empty.")

    if not isinstance(N, int) or N < 1 or dt <= 0:
        raise ValueError("Invalid simulation parameters.")

    t = np.arange(N) * dt

    theta = system.theta(t)
    positions = system.positions(t)

    fig, (ax, graph) = plt.subplots(1, 2, figsize=(10, 5))

    L = system.L

    ax.set(
        xlim=(-1.2*L, 1.2*L),
        ylim=(-1.2*L, 1.2*L),
        aspect='equal',
        title='System of oscillators'
    )

    ax.grid(alpha=0.25)
    ax.plot(0, 0, 'ko')

    rods, = ax.plot([], [], 'o-', lw=3, markersize=10)

    clock = ax.text(
        0.03, 0.95, '',
        transform=ax.transAxes,
        va='top'
    )

    graph.set(
        xlabel='Time',
        ylabel='Angle (rad)',
        title='Angular displacement'
    )

    graph.set_xlim(0, max(dt, t[-1]))

    margin = max(0.05, 0.1*np.ptp(theta))

    graph.set_ylim(
        theta.min()-margin,
        theta.max()+margin
    )

    graph.grid(alpha=0.25)

    trace, = graph.plot([], [])
    dot, = graph.plot([], [], 'o')

    def update(i):

        X = [x[i] for x, y in positions]
        Y = [y[i] for x, y in positions]

        rods.set_data(X, Y)

        trace.set_data(t[:i+1], theta[:i+1])
        dot.set_data([t[i]], [theta[i]])

        clock.set_text(
            f't = {t[i]:.2f}\n'
            f'θ = {theta[i]:.3f} rad'
        )

        return rods, trace, dot, clock

    fig.tight_layout()

    animation = FuncAnimation(
        fig, update,
        frames=N,
        interval=dt*1000,
        repeat=False,
        blit=True
    )

    plt.show()

    return animation


if __name__ == '__main__':
    o1 = Oscillator(m=1, L=1, c=0.3, omega=2)
    o2 = Oscillator(m=2, L=1, c=0.5, omega=3)
    o3 = Oscillator(m=1, L=1, c=0.2, omega=4)

    system = System([o1, o2, o3])

    animation = simulate(system, N=1000, dt=0.02)
