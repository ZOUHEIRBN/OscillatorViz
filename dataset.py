import torch
from torch.utils.data import TensorDataset, DataLoader


def make_dataset(n_pairs, seq_len=8, vocab_size=8000, seed=42):

    generator = torch.Generator().manual_seed(seed)

    # Random background tokens
    fillers = torch.randint(
        46, vocab_size,
        (n_pairs, seq_len - 2),
        generator=generator
    )

    # Same tokens, different order
    class_0 = torch.cat([
        torch.tensor([[12, 45]]).repeat(n_pairs, 1),
        fillers
    ], dim=1)

    class_1 = torch.cat([
        torch.tensor([[45, 12]]).repeat(n_pairs, 1),
        fillers
    ], dim=1)

    X = torch.cat([class_0, class_1])

    y = torch.cat([
        torch.zeros(n_pairs, dtype=torch.long),
        torch.ones(n_pairs, dtype=torch.long)
    ])

    return TensorDataset(X, y)


train_loader = DataLoader(
    make_dataset(5000, seed=42),
    batch_size=None,
    shuffle=True
)

val_loader = DataLoader(
    make_dataset(1000, seed=43),
    batch_size=None,
    shuffle=False
)