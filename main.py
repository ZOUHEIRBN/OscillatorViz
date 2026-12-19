import matplotlib

matplotlib.use("Agg")

import torch

from trainable.classifier import OscillatorClassifier
from trainer import Trainer
from dataset import SyntheticDataset


if __name__ == "__main__":

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_data = SyntheticDataset(
        n_pairs=5000,
        seed=42
    )

    val_data = SyntheticDataset(
        n_pairs=1000,
        seed=43
    )

    train_loader = train_data.get_loader(shuffle=True)
    val_loader = val_data.get_loader()

    model = OscillatorClassifier(
        vocab_size=8000,
        num_classes=2,
        T=20.0
    ).to(device)

    trainer = Trainer(
        model=model,
        lr=0.001,
        max_grad_norm=1.0,
        metric_interval=100,
        probe_ids=(12, 45, 78, 12),
        vis_n=500,
        output_dir="snapshots"
    )

    print(f"Training on {device}")

    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=1
    )