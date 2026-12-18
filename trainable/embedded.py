from matplotlib.colors import to_hex
from matplotlib.pyplot import colormaps
import torch
from torch import nn
from torch.nn import functional as F

from oscillator import RelativeOscillator as Oscillator
from system import RelativeSystem as System


class EmbeddingOscillator(nn.Module):

    def __init__(self, vocab_size=8000):

        super().__init__()

        self.vocab_size = vocab_size

        # Trainable embedding tables
        self.m = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.L = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.c = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.omega = nn.Embedding(vocab_size, 1, dtype=torch.float64)

        # Frozen phases
        self.register_buffer(
            "phi",
            torch.zeros(vocab_size, 1, dtype=torch.float64)
        )

        # Shared system parameters
        self.K = nn.Parameter(torch.tensor(.1, dtype=torch.float64))
        self.C = nn.Parameter(torch.tensor(.1, dtype=torch.float64))

        self.initialize()

    def initialize(self):

        nn.init.uniform_(self.m.weight, 0, 1)
        nn.init.uniform_(self.L.weight, 0, 1)
        nn.init.uniform_(self.c.weight, -2, 1)
        nn.init.uniform_(self.omega.weight, -3, 3)

    def get_system(self, ids, palette=System.DEFAULT_PALETTE):
        ids = torch.as_tensor(
            ids, dtype=torch.long,
            device=self.K.device
        )

        m = F.softplus(self.m(ids)).squeeze(-1)
        L = F.softplus(self.L(ids)).squeeze(-1)
        c = F.softplus(self.c(ids)).squeeze(-1)

        omega = self.omega(ids).squeeze(-1)
        phi = self.phi[ids].squeeze(-1)

        cmap = colormaps[palette]

        oscillators = [
            Oscillator(
                mi, Li, ci, wi,
                phi=pi,
                color=to_hex(cmap(i % cmap.N))
            )
            for i, (mi, Li, ci, wi, pi)
            in enumerate(zip(m, L, c, omega, phi))
        ]

        for o, oid in zip(oscillators, ids.tolist()):
            o.id = oid

        return System(oscillators, K=self.K, C=self.C)

    def forward(self, ids, t):

        system = self.get_system(ids)

        return system.theta(t)