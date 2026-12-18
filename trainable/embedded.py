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

        # Original physical parameters
        self.m = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.L = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.c = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.omega = nn.Embedding(vocab_size, 1, dtype=torch.float64)

        # Internal reference parameters
        self.c_ref = nn.Embedding(vocab_size, 1, dtype=torch.float64)
        self.omega_ref = nn.Embedding(vocab_size, 1, dtype=torch.float64)

        # Frozen phases
        self.register_buffer(
            "phi",
            torch.zeros(vocab_size, 1, dtype=torch.float64)
        )

        self.register_buffer(
            "phi_ref",
            torch.zeros(vocab_size, 1, dtype=torch.float64)
        )

        # Shared system parameters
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

        nn.init.uniform_(self.m.weight, 0, 1)
        nn.init.uniform_(self.L.weight, 0, 1)

        nn.init.uniform_(self.c.weight, -2, 1)
        nn.init.uniform_(self.omega.weight, -3, 3)

        nn.init.uniform_(self.c_ref.weight, -2, 1)
        nn.init.uniform_(self.omega_ref.weight, -3, 3)

    # ==========================================
    # SYSTEM GENERATION
    # ==========================================

    def get_system(self, ids, palette=System.DEFAULT_PALETTE):

        ids = torch.as_tensor(
            ids,
            dtype=torch.long,
            device=self.K.device
        )

        m = F.softplus(self.m(ids)).squeeze(-1)
        L = F.softplus(self.L(ids)).squeeze(-1)

        c = F.softplus(self.c(ids)).squeeze(-1)
        omega = self.omega(ids).squeeze(-1)

        c_ref = F.softplus(self.c_ref(ids)).squeeze(-1)
        omega_ref = self.omega_ref(ids).squeeze(-1)

        phi = self.phi[ids].squeeze(-1)
        phi_ref = self.phi_ref[ids].squeeze(-1)

        cmap = colormaps[palette]

        oscillators = []

        for i, oid in enumerate(ids.tolist()):

            o = Oscillator(
                m[i],
                L[i],
                c[i],
                omega[i],
                phi=phi[i],
                c_ref=c_ref[i],
                omega_ref=omega_ref[i],
                phi_ref=phi_ref[i],
                color=to_hex(cmap(i % cmap.N))
            )

            o.id = oid

            oscillators.append(o)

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

        return system.theta(t)