from oscillator import Oscillator
from system import System
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def simulate(system, N=1000, dt=0.02):

    # ==========================================
    # VISUAL CONFIGURATION
    # ==========================================

    COLOR_A = system[-1].color
    COLOR_B = 'darkorange'
    COLOR_C = 'royalblue'
    COLOR_D = 'seagreen'

    COLOR_ORIGIN = 'C3'
    COLOR_DOT = 'C0'

    ROD_WIDTH = 3
    MASS_SIZE = 10
    TRACE_WIDTH = 1.5

    # ==========================================
    # INITIALIZATION
    # ==========================================

    if len(system) == 0:
        raise ValueError("The system is empty.")

    if N < 1 or dt <= 0:
        raise ValueError("Invalid simulation parameters.")

    t = np.arange(N) * dt

    theta = system.theta(t)
    positions = system.positions(t)
    x, y = positions[-1]

    L = system.L
    limit = 1.2 * L

    fig, axes = plt.subplot_mosaic(
        [
            ['S', 'S', 'S', 'A', 'A', 'A'],
            ['S', 'S', 'S', 'A', 'A', 'A'],
            ['S', 'S', 'S', 'B', 'C', 'D']
        ],
        figsize=(16, 8),
        layout='constrained'
    )

    # ==========================================
    # S — SYSTEM SIMULATION
    # ==========================================

    ax = axes['S']

    ax.set(
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect='equal',
        title='System of oscillators'
    )

    ax.grid(alpha=0.25)
    ax.plot(0, 0, 'o', color=COLOR_ORIGIN)

    rods = []

    for oscillator in system:

        rod, = ax.plot(
            [], [],
            color=oscillator.color,
            lw=ROD_WIDTH,
            marker='o',
            markersize=MASS_SIZE,
            markevery=[1]
        )

        rods.append(rod)

    clock = ax.text(
        0.03, 0.95, '',
        transform=ax.transAxes,
        va='top'
    )

    # ==========================================
    # A — CARTESIAN TRAJECTORY
    # ==========================================

    trajectory = axes['A']

    trajectory.set(
        xlabel='X (m)',
        ylabel='Y (m)',
        title='Endpoint trajectory',
        xlim=(-limit, limit),
        ylim=(-limit, limit),
        aspect='auto'
    )

    trajectory.grid(alpha=0.25)

    path, = trajectory.plot(
        [], [],
        color=COLOR_A,
        lw=TRACE_WIDTH
    )

    endpoint, = trajectory.plot(
        [], [],
        'o',
        color=COLOR_DOT
    )

    # ==========================================
    # B, C, D — TIME SERIES
    # ==========================================

    signals = {
        'B': (x, 'X(t)', 'X (m)', COLOR_B),
        'C': (y, 'Y(t)', 'Y (m)', COLOR_C),
        'D': (theta, 'θ(t)', 'Angle (rad)', COLOR_D)
    }

    traces = {}
    dots = {}

    for key, (values, title, ylabel, color) in signals.items():

        graph = axes[key]

        graph.set(
            title=title,
            xlabel='Time',
            ylabel=ylabel
        )

        graph.set_xlim(0, max(dt, t[-1]))

        margin = max(0.05, 0.1 * np.ptp(values))

        graph.set_ylim(
            values.min() - margin,
            values.max() + margin
        )

        graph.grid(alpha=0.25)

        traces[key], = graph.plot(
            [], [],
            color=color,
            lw=TRACE_WIDTH
        )

        dots[key], = graph.plot(
            [], [],
            'o',
            color=COLOR_DOT
        )

    # ==========================================
    # ANIMATION
    # ==========================================

    def update(i):

        # Update individual oscillators
        for j, rod in enumerate(rods):

            x1, y1 = positions[j]
            x2, y2 = positions[j + 1]

            rod.set_data(
                [x1[i], x2[i]],
                [y1[i], y2[i]]
            )

        # Update displayed information
        clock.set_text(
            f't = {t[i]:.2f}\n'
            f'X = {x[i]:.3f} m\n'
            f'Y = {y[i]:.3f} m\n'
            f'θ = {theta[i]:.3f} rad'
        )

        # Update Cartesian trajectory
        path.set_data(x[:i+1], y[:i+1])
        endpoint.set_data([x[i]], [y[i]])

        # Update time series
        for key, (values, _, _, _) in signals.items():

            traces[key].set_data(
                t[:i+1], values[:i+1]
            )

            dots[key].set_data(
                [t[i]], [values[i]]
            )

        return (
            *rods,
            clock,
            path,
            endpoint,
            *traces.values(),
            *dots.values()
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=N,
        interval=dt * 1000,
        repeat=False,
        blit=True
    )

    plt.show()

    return animation

if __name__ == '__main__':
    o1 = Oscillator(m=1, L=1, c=0.3, omega=2, color="red")
    o2 = Oscillator(m=1, L=1, c=0.5, omega=3, color="green")
    o3 = Oscillator(m=1, L=1, c=0.2, omega=4, color="purple")

    system = System([o1, o2, o3])

    animation = simulate(system, N=1000, dt=0.02)
