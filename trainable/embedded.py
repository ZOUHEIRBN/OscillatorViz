from matplotlib.colors import to_hex
from matplotlib.pyplot import colormaps

import torch
from torch import nn
from torch.nn import functional as F

from oscillator import RelativeOscillator as Oscillator
from system import RelativeSystem as System


class EmbeddingOscillator(nn.Module):
    DELTA_MAX = 0.1

    INITIALIZATION = {
        "L":          (0.0, 1.0),
        "r":          (-0.15, -0.05),
        "delta_r":    (0.0, DELTA_MAX),
        "q":          (-0.6, -0.4),
        "delta_q":    (0.0, DELTA_MAX),
        "R":          (0.5, 2.0),
        "delta_R":    (0.0, DELTA_MAX),
        "beta":       (-1.0, 1.0),
        "delta_beta": (0.0, DELTA_MAX),
        "phi":        (-torch.pi, torch.pi),
        "delta_phi":  (0.0, DELTA_MAX)
    }

    def __init__(self, vocab_size=8000, n_coeffs=32):

        super().__init__()

        self.vocab_size = vocab_size
        self.n_coeffs=n_coeffs

        # Eleven independently trainable embeddings
        for name in Oscillator.PARAMETERS:

            setattr(
                self,
                name,
                nn.Embedding(
                    vocab_size, 1,
                    dtype=torch.float64
                )
            )

        # Global trainable coefficients
        self.K = nn.Parameter(
            torch.tensor(.1, dtype=torch.float64)
        )

        self.C = nn.Parameter(
            torch.tensor(.1, dtype=torch.float64)
        )

        self.initialize()

    # ==========================================
    # INITIALIZATION
    # ==========================================

    def initialize(self):

        for name, (low, high) in self.INITIALIZATION.items():

            nn.init.uniform_(
                getattr(self, name).weight,
                low, high
            )

    # ==========================================
    # SYSTEM GENERATION
    # ==========================================

    def get_system(self, ids, palette=System.DEFAULT_PALETTE):

        ids = torch.as_tensor(
            ids,
            dtype=torch.long,
            device=self.K.device
        )

        parameters = {
            name: getattr(self, name)(ids).squeeze(-1)
            for name in Oscillator.PARAMETERS
        }

        for name in ("r", "q", "R", "beta", "phi"):
            delta = f"delta_{name}"

            parameters[delta] = (
                self.DELTA_MAX
                * torch.abs(parameters[delta])
            )

        # Ensure positive rod lengths
        parameters["L"] = F.softplus(parameters["L"])

        cmap = colormaps[palette]

        oscillators = []

        for i, oid in enumerate(ids.tolist()):

            values = {
                name: value[i]
                for name, value in parameters.items()
            }

            oscillator = Oscillator(
                **values,
                color=to_hex(cmap(i % cmap.N))
            )

            oscillator.id = oid

            oscillators.append(oscillator)

        return System(
            oscillators,
            K=self.K,
            C=self.C
        )

    # ==========================================
    # FORWARD PASS
    # ==========================================
    
    def forward(self, ids, t):

        system = self.get_system(ids)

        theta = system.theta(t, unwrap=True)
        rho = system.rho(t)

        def fourier(signal):

            spectrum = torch.fft.rfft(
                signal,
                norm="forward"
            )
            spectrum = 2 * spectrum[1:self.n_coeffs + 1]

            return torch.view_as_real(spectrum).flatten()
        
        return torch.cat([
            fourier(theta),
            fourier(rho)
        ])