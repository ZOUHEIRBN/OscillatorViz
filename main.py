from oscillator import Oscillator
from system import System
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def simulate(system, N=1000, dt=0.02):

    # ==========================================
    # VALIDATION
    # ==========================================

    if len(system) == 0:
        raise ValueError("The system is empty.")

    if not isinstance(N, int) or N < 1 or dt <= 0:
        raise ValueError("Invalid simulation parameters.")

    # ==========================================
    # VISUAL CONFIGURATION
    # ==========================================

    COLOR_A = system[-1].color
    COLOR_B = 'darkorange'
    COLOR_C = 'royalblue'
    COLOR_D = 'seagreen'

    COLORS_E = [o.color for o in system]
    COLOR_F = 'saddlebrown'

    COLOR_ORIGIN = 'C3'
    COLOR_DOT = 'C0'

    ROD_WIDTH = 3
    MASS_SIZE = 10
    TRACE_WIDTH = 1.5

    # ==========================================
    # INITIALIZATION
    # ==========================================

    t = np.arange(N) * dt

    positions = system.positions(t)
    x, y = positions[-1]

    theta = np.arctan2(x, -y)
    rho = np.hypot(x, y)

    # Individual oscillator angles
    angles = np.array([
        o.theta(t, system.K, system.C)
        for o in system
    ])

    # Relative angular displacements
    deltas = np.diff(angles, axis=0)
    deltas = np.vstack((angles[0], deltas))
    
    L = system.L
    limit = 1.2 * L


    fig, axes = plt.subplot_mosaic(
        [
            ['S', 'S', 'S', 'H', 'H', 'A', 'A', 'A'],
            ['S', 'S', 'S', 'H', 'H', 'A', 'A', 'A'],
            ['S', 'S', 'S', 'H', 'H', 'A', 'A', 'A'],
            ['E', 'E', 'E', 'E', 'B', 'B', 'C', 'C'],
            ['E', 'E', 'E', 'E', 'D', 'D', 'F', 'F']
        ],
        figsize=(18, 9),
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
            markersize=MASS_SIZE * np.log1p(oscillator.m),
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
        'D': (theta, 'θ(t)', 'Angle (rad)', COLOR_D),
        'F': (rho, 'ρ(t)', 'Distance (m)', COLOR_F)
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
    # E — RELATIVE ANGULAR DISPLACEMENTS
    # ==========================================

    delta_graph = axes['E']

    delta_graph.set(
        title='Relative angular displacements',
        xlabel='Time',
        ylabel='δ (rad)'
    )

    delta_graph.set_xlim(0, max(dt, t[-1]))
    delta_graph.grid(alpha=0.25)

    delta_traces = []

    if len(deltas) > 0:

        margin = max(0.05, 0.1 * np.ptp(deltas))

        delta_graph.set_ylim(
            deltas.min() - margin,
            deltas.max() + margin
        )

        for j, values in enumerate(deltas):

            line, = delta_graph.plot(
                [], [],
                color=COLORS_E[j],
                lw=TRACE_WIDTH,
                label=f'δ{j+1}(t)'
            )

            delta_traces.append(line)

        delta_graph.legend(loc='upper right')

    else:
        delta_graph.set_ylim(-1, 1)


    # ==========================================
    # H — SYSTEM CONFIGURATION HEATMAP
    # ==========================================

    heat = axes['H']

    param_names = ['m', 'L', 'c', 'ω']

    config = np.array([
        [o.m, o.L, o.c, o.omega]
        for o in system
    ], dtype=float)
    # shape: (n_oscillators, 4)

    minimum = config.min(axis=0, keepdims=True)
    maximum = config.max(axis=0, keepdims=True)

    span = maximum - minimum

    normalized = np.divide(
        config - minimum,
        span,
        out=np.full_like(config, 0.5),
        where=span != 0
    )

    im = heat.imshow(
        normalized,
        cmap='RdBu',
        vmin=0,
        vmax=1,
        aspect='auto',
        interpolation='nearest'
    )

    heat.set_xticks(
        np.arange(-0.5, config.shape[1], 1), minor=True
    )

    heat.set_yticks(
        np.arange(-0.5, config.shape[0], 1), minor=True
    )

    heat.grid(
        which='minor',
        color='black',
        linestyle='-',
        linewidth=.3
    )

    heat.tick_params(which='minor', length=0)

    heat.set_title('System config')

    heat.set_xticks(np.arange(len(param_names)))
    heat.set_xticklabels(param_names)

    heat.set_yticks(np.arange(len(system)))
    heat.set_yticklabels([f'O{i+1}' for i in range(len(system))])

    # color oscillator labels using oscillator colors
    for i, label in enumerate(heat.get_yticklabels()):
        label.set_color(system[i].color)
        label.set_fontweight('bold')

    # annotate cells    
    for i in range(config.shape[0]):
        for j in range(config.shape[1]):
            value = config[i, j]

            r, g, b, _ = im.cmap(im.norm(normalized[i, j]))
            luminance = 0.299*r + 0.587*g + 0.114*b

            heat.text(
                j, i, f'{value:.2f}',
                ha='center',
                va='center',
                color='black' if luminance > 0.5 else 'white',
                fontsize=8
            )

    # optional: show shared system constants under the heatmap
    heat.text(
        0.5, -0.10,
        f'K = {system.K:.2f}    C = {system.C:.2f}',
        transform=heat.transAxes,
        ha='center', va='top',
        fontsize=9
    )

    # ==========================================
    # ANIMATION
    # ==========================================

    def update(i):

        # Individual oscillators
        for j, rod in enumerate(rods):

            x1, y1 = positions[j]
            x2, y2 = positions[j + 1]

            rod.set_data(
                [x1[i], x2[i]],
                [y1[i], y2[i]]
            )

        # System information
        clock.set_text(
            f't = {t[i]:.2f}\n'
            f'X = {x[i]:.3f} m\n'
            f'Y = {y[i]:.3f} m\n'
            f'θ = {theta[i]:.3f} rad'
        )

        # Cartesian trajectory
        path.set_data(x[:i+1], y[:i+1])
        endpoint.set_data([x[i]], [y[i]])

        # Time series
        for key, (values, _, _, _) in signals.items():

            traces[key].set_data(
                t[:i+1], values[:i+1]
            )

            dots[key].set_data(
                [t[i]], [values[i]]
            )

        # Relative angular displacements
        for j, line in enumerate(delta_traces):

            line.set_data(
                t[:i+1],
                deltas[j, :i+1]
            )

        return (
            *rods,
            clock,
            path,
            endpoint,
            *traces.values(),
            *dots.values(),
            *delta_traces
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
    system = System([
        Oscillator(m=1, L=1,  c=0.1,  omega=-0.1, color="red"),
        Oscillator(m=1, L=.8, c=1,  omega=0.1, color="green"),
        Oscillator(m=1, L=.4, c=1, omega=-2.1, color="purple"),
        Oscillator(m=10, L=1,  c=2,  omega=3.1, color="magenta"),
    ], K=.1, C=.1)

    animation = simulate(system, N=1000, dt=0.02)