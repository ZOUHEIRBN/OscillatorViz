import torch
from torch import nn

from .embedded import EmbeddingOscillator


class OscillatorClassifier(nn.Module):

    def __init__(
        self,
        vocab_size=8000,
        num_classes=2,
        T=20.0
    ):

        super().__init__()

        self.vocab_size = vocab_size
        self.num_classes = num_classes

        self.oscillator = EmbeddingOscillator(
            vocab_size=vocab_size
        )

        self.classifier = nn.Linear(
            2 * self.oscillator.n_coeffs,
            num_classes,
            dtype=torch.float64
        )

        self.register_buffer(
            "t",
            torch.tensor(T, dtype=torch.float64)
        )

    def encode(self, ids):

        theta = self.oscillator(ids, self.t)
        return theta


    def forward(self, ids):

        return self.classifier(self.encode(ids))