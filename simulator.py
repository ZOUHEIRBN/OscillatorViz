from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch


class Simulator:
    # Visual configuration
    COLOR_X = 'darkorange'
    COLOR_Y = 'royalblue'
    COLOR_THETA = 'seagreen'
    COLOR_RHO = 'saddlebrown'
    COLOR_ORIGIN = 'C3'
    COLOR_DOT = 'C0'
    CONFIG_CMAP = 'RdBu'
    ROD_WIDTH = 3
    MASS_SIZE = 10
    TRACE_WIDTH = 1.5
    GRID_ALPHA = .25
    FIGSIZE = (18, 9)
    N_FOURIER_COMPONENTS = 20


    def __init__(self, system, N=1000, dt=.02):
        if not len(system):
            raise ValueError('The system is empty.')
        if not isinstance(N, (int, np.integer)) or N < 1 or not np.isfinite(dt) or dt <= 0:
            raise ValueError('Invalid simulation parameters.')
        self.system = system
        self.N, self.dt = N, dt
        self.animation = None
        self.prepare_data()
        self.create_layout()
        self.plot_system()
        self.plot_config()
        self.plot_trajectory()
        self.plot_x()
        self.plot_y()
        self.plot_theta()
        self.plot_rho()
        self.plot_deltas()
        self.plot_theta_fft()
        self.plot_rho_fft()
        self.plot_training()

    @staticmethod
    def _numpy(value):

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()

        return np.asarray(value)

    def _fourier(self, values):
        N = len(values)

        frequencies = np.fft.rfftfreq(N, d=self.dt)

        # Remove the constant component
        centered = values - np.mean(values)

        amplitudes = 2 * np.abs(np.fft.rfft(centered)) / N

        if N % 2 == 0:
            amplitudes[-1] /= 2

        maximum = amplitudes.max()

        if maximum > 1e-12:
            amplitudes /= maximum
        else:
            amplitudes[:] = 0

        return frequencies, amplitudes

    @torch.no_grad()
    def prepare_data(self):

        self.t = np.arange(self.N) * self.dt

        self.positions = [
            (self._numpy(x), self._numpy(y))
            for x, y in self.system.positions(self.t)
        ]

        self.x, self.y = self.positions[-1]

        self.theta = self.system.theta(self.t)
        
        self.rho = np.hypot(self.x, self.y)

        self.angles = self._numpy(
            self.system.angles(self.t)
        )

        self.deltas = self._numpy(
            self.system.deltas(self.t)
        )

        self.limit = 1.2 * self._numpy(self.system.L).item()

    def create_layout(self):
        mosaic = [
                ['S','S','S','H','H','A','A','A','A'],
                ['S','S','S','H','H','A','A','A','A'],
                ['S','S','S','B','B','B','C','C','C'],
                ['E','E','E','D','D','D','F','F','F'],
                ['E','E','E','I','I','I','J','J','J'], 
            ]
    
        self.fig, self.axes = plt.subplot_mosaic(
            mosaic,
            figsize=self.FIGSIZE, layout='constrained',
            gridspec_kw={'height_ratios': [1, 1, .75, .75, 2]},
        )

    @torch.no_grad()
    def refresh_system(self, system):

        self.system = system

        self.prepare_data()

        # Clear all panels except training progress
        for key, ax in self.axes.items():

            if key != "A":
                ax.clear()

        self.plot_system()
        self.plot_config()
        self.plot_x()
        self.plot_y()
        self.plot_theta()
        self.plot_rho()
        self.plot_deltas()
        self.plot_theta_fft()
        self.plot_rho_fft()

        self.update(self.N - 1)

        self.fig.canvas.draw_idle()

    def plot_system(self):
        ax = self.axes['S']
        ax.set(xlim=(-self.limit, self.limit), ylim=(-self.limit, self.limit),
               aspect='equal', title='System of oscillators')
        ax.grid(alpha=self.GRID_ALPHA)
        ax.plot(0, 0, 'o', color=self.COLOR_ORIGIN)
        self.rods = []
        for o in self.system:
            rod, = ax.plot([], [], color=o.color, lw=self.ROD_WIDTH,
                           marker='o', markersize=self.MASS_SIZE * np.sqrt(self._numpy(o.m).item()),
                           markevery=[1])
            self.rods.append(rod)
        self.clock = ax.text(.03, .95, '', transform=ax.transAxes, va='top')

    def update_system(self, i):
        for j, rod in enumerate(self.rods):
            x1, y1 = self.positions[j]
            x2, y2 = self.positions[j+1]
            rod.set_data([x1[i], x2[i]], [y1[i], y2[i]])
        self.clock.set_text(f't = {self.t[i]:.2f}\nX = {self.x[i]:.3f} m\n'
                            f'Y = {self.y[i]:.3f} m\nθ = {self.theta[i]:.3f} rad')
        return (*self.rods, self.clock)

    def plot_config(self):
        ax = self.axes["H"]

        names = self.system[0].PARAMETERS

        config = np.array([
            [
                self._numpy(getattr(o, name)).item()
                for o in self.system
            ]
            for name in names
        ], dtype=float)

        lo = config.min(axis=1, keepdims=True)
        span = config.max(axis=1, keepdims=True) - lo

        normalized = np.divide(
            config - lo,
            span,
            out=np.full_like(config, .5),
            where=span != 0
        )

        im = ax.imshow(
            normalized,
            cmap=self.CONFIG_CMAP,
            vmin=0,
            vmax=1,
            aspect="auto",
            interpolation="nearest"
        )

        ax.set_title("System config")

        ax.set_yticks(
            np.arange(len(names)),
            labels=[
                "L",
                "r", "Δr",
                "q", "Δq",
                "R", "ΔR",
                "β", "Δβ",
                "φ", "Δφ"
            ]
        )

        ax.set_xticks(
            np.arange(len(self.system)),
            labels=[
                f'O{getattr(o, "id", i + 1)}'
                for i, o in enumerate(self.system)
            ]
        )

        for o, label in zip(self.system, ax.get_xticklabels()):

            label.set_color(o.color)
            label.set_fontweight("bold")

        for i, j in np.ndindex(config.shape):

            red, green, blue, _ = im.cmap(
                im.norm(normalized[i, j])
            )

            luminance = .299*red + .587*green + .114*blue

            ax.text(
                j, i,
                f"{config[i, j]:.2f}",
                ha="center",
                va="center",
                color="black" if luminance > .5 else "white",
                fontsize=8
            )

        ax.set_xlabel(
            f"K = {self._numpy(self.system.K):.2f}    "
            f"C = {self._numpy(self.system.C):.2f}"
        )
        

    def plot_trajectory(self):
        ax = self.axes['S']
        ax.set(xlim=(-self.limit, self.limit), ylim=(-self.limit, self.limit),
               aspect='equal', title='System of oscillators')

        self.path, = ax.plot(
            [], [],
            color="lightgray",
            lw=self.TRACE_WIDTH,
            zorder=1
        )

        self.endpoint, = ax.plot([], [], 'x', color=self.system[-1].color)
        ax.grid(alpha=self.GRID_ALPHA)
        
    def update_trajectory(self, i):
        self.path.set_data(self.x[:i+1], self.y[:i+1])
        self.endpoint.set_data([self.x[i]], [self.y[i]])
        return self.path, self.endpoint

    def _plot_signal(self, key, values, title, ylabel, color):
        ax = self.axes[key]
        ax.set(title=title, xlabel='Time', ylabel=ylabel, xlim=(0, max(self.dt,self.t[-1])))
        margin = max(.05, .1*np.ptp(values))
        ax.set_ylim(values.min()-margin, values.max()+margin)
        ax.grid(alpha=self.GRID_ALPHA)
        line, = ax.plot([], [], color=color, lw=self.TRACE_WIDTH)
        dot, = ax.plot([], [], 'o', color=self.COLOR_DOT)
        return line, dot

    def _update_signal(self, artists, values, i):
        line, dot = artists
        line.set_data(self.t[:i+1], values[:i+1])
        dot.set_data([self.t[i]], [values[i]])
        return line, dot

    def plot_x(self):
        self.x_artists = self._plot_signal('B', self.x, 'X(t)', 'X (m)', self.COLOR_X)

    def update_x(self, i):
        return self._update_signal(self.x_artists, self.x, i)

    def plot_y(self):
        self.y_artists = self._plot_signal('C', self.y, 'Y(t)', 'Y (m)', self.COLOR_Y)

    def update_y(self, i):
        return self._update_signal(self.y_artists, self.y, i)

    def plot_theta(self):
        self.theta_artists = self._plot_signal('D', self.theta, 'θ(t)', 'Angle (rad)', self.COLOR_THETA)

    def update_theta(self, i):
        return self._update_signal(self.theta_artists, self.theta, i)

    def plot_rho(self):
        self.rho_artists = self._plot_signal('F', self.rho, 'ρ(t)', 'Distance (m)', self.COLOR_RHO)

    def update_rho(self, i):
        return self._update_signal(self.rho_artists, self.rho, i)

    def plot_deltas(self):
        ax = self.axes['E']
        ax.set(title='Relative angular displacements', xlabel='Time', ylabel='δ (rad)',
               xlim=(0, max(self.dt, self.t[-1])))
        margin = max(.05, .1*np.ptp(self.deltas))
        ax.set_ylim(self.deltas.min()-margin, self.deltas.max()+margin)
        ax.grid(alpha=self.GRID_ALPHA)
        self.delta_traces = []
        for j, o in enumerate(self.system):
            line, = ax.plot([], [], color=o.color, lw=self.TRACE_WIDTH, label=f'δ{j+1}(t)')
            self.delta_traces.append(line)
        ax.legend(loc='upper right')

    def update_deltas(self, i):
        for j, line in enumerate(self.delta_traces):
            line.set_data(self.t[:i+1], self.deltas[j,:i+1])
        return tuple(self.delta_traces)
    
    def plot_theta_fft(self):
        ax = self.axes['I']

        self.theta_fft_bars = ax.bar(
            np.arange(self.N_FOURIER_COMPONENTS),
            np.zeros(self.N_FOURIER_COMPONENTS),
            color=self.COLOR_THETA,
            width=0.8
        )

        ax.set(
            title='Normalized fourier spectrum of θ',
            xlabel='Frequency bin (k)',
            ylabel='Amplitude (rad)',
            xlim=(-0.5, self.N_FOURIER_COMPONENTS - .5),
            ylim=(0, 1.05)
        )

        ax.grid(alpha=self.GRID_ALPHA)

    def update_theta_fft(self, i):
        _, amplitudes = self._fourier(
            np.unwrap(self.theta[:i+1])
        )

        for k, bar in enumerate(self.theta_fft_bars):

            bar.set_height(
                amplitudes[k] if k < len(amplitudes) else 0
            )

        return tuple(self.theta_fft_bars)

    def plot_rho_fft(self):
        ax = self.axes['J']

        self.rho_fft_bars = ax.bar(
            np.arange(self.N_FOURIER_COMPONENTS),
            np.zeros(self.N_FOURIER_COMPONENTS),
            color=self.COLOR_RHO,
            width=0.8
        )

        ax.set(
            title='Normalized Fourier spectrum of ρ',
            xlabel='Frequency bin (k)',
            ylabel='Amplitude (m)',
            xlim=(-0.5, self.N_FOURIER_COMPONENTS - .5),
            ylim=(0, 1.05)
        )

        ax.grid(alpha=self.GRID_ALPHA)

    def update_rho_fft(self, i):
        _, amplitudes = self._fourier(
            self.rho[:i+1]
        )

        for k, bar in enumerate(self.rho_fft_bars):

            bar.set_height(
                amplitudes[k] if k < len(amplitudes) else 0
            )

        return tuple(self.rho_fft_bars)
    

    def plot_training(self):
        ax = self.axes["A"]
        self.training_history = defaultdict(dict)

        ax.set_axis_on()

        ax.set(
            title="Training progress",
            xlabel="Epoch",
            ylabel="Loss"
        )

        ax.grid(alpha=self.GRID_ALPHA)

        self.training_history = {
            "train": {},
            "val": {}
        }

        self.train_loss_line, = ax.plot(
            [], [],
            color="royalblue",
            marker="o",
            label="Training loss"
        )

        self.val_loss_line, = ax.plot(
            [], [],
            color="darkorange",
            marker="o",
            label="Validation loss"
        )

        ax.legend()

    def update_training(self, history):
        ax = self.axes["A"]

        for mode, line in [
            ("train", self.train_loss_line),
            ("val", self.val_loss_line)
        ]:

            records = [
                h for h in history
                if h["mode"] == mode
            ]

            line.set_data(
                [h["epoch"] for h in records],
                [h["loss"] for h in records]
            )

        ax.relim()
        ax.autoscale_view()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def update(self, i):
        return (*self.update_system(i), *self.update_trajectory(i),
                *self.update_x(i), *self.update_y(i), *self.update_theta(i),
                *self.update_rho(i), *self.update_deltas(i), 
                *self.update_theta_fft(i), *self.update_rho_fft(i),)

    def run(self):
        self.animation = FuncAnimation(self.fig, self.update, frames=self.N,
                                       interval=self.dt*self.N, repeat=False, blit=True)
        plt.show()
        return self.animation
