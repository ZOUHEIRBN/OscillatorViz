import torch

from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader


class Dataset(TorchDataset):

    def __init__(
        self, sequences, labels,
        vocab_size, num_classes
    ):

        self.sequences = [
            torch.as_tensor(seq, dtype=torch.long)
            for seq in sequences
        ]

        self.labels = torch.as_tensor(
            labels, dtype=torch.long
        )

        self.vocab_size = vocab_size
        self.num_classes = num_classes

        if len(self.sequences) != len(self.labels):
            raise ValueError("Dataset size mismatch.")

    def __len__(self):

        return len(self.labels)

    def __getitem__(self, index):

        return self.sequences[index], self.labels[index]

    def get_loader(self, batch_size=None, shuffle=False):

        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle
        )


class SyntheticDataset(Dataset):

    def __init__(
        self,
        n_pairs=5000,
        seq_len=8,
        vocab_size=8000,
        seed=42
    ):

        generator = torch.Generator().manual_seed(seed)

        fillers = torch.randint(
            46, vocab_size,
            (n_pairs, seq_len - 2),
            generator=generator
        )

        class_0 = torch.cat([
            torch.tensor([[12, 45]]).repeat(n_pairs, 1),
            fillers
        ], dim=1)

        class_1 = torch.cat([
            torch.tensor([[45, 12]]).repeat(n_pairs, 1),
            fillers
        ], dim=1)

        sequences = torch.cat([
            class_0, class_1
        ])

        labels = torch.cat([
            torch.zeros(n_pairs, dtype=torch.long),
            torch.ones(n_pairs, dtype=torch.long)
        ])

        super().__init__(
            sequences=sequences,
            labels=labels,
            vocab_size=vocab_size,
            num_classes=2
        )