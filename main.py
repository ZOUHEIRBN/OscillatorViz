from datetime import datetime
import matplotlib

matplotlib.use("Agg")

import torch

from trainable.classifier import OscillatorClassifier
from trainer import Trainer
from dataset import TextDataset


if __name__ == "__main__":
    print("Starting program...", flush=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    DATASET_ID = "stanfordnlp/sst2"

    train_dataset, val_dataset = TextDataset.load_hf_dataset(
        dataset_id=DATASET_ID,
        train_size=10000
    )

    train_loader = train_dataset.get_loader(shuffle=True, batch_size=32)
    val_loader = val_dataset.get_loader(batch_size=12)

    model = OscillatorClassifier(
        vocab_size=train_dataset.vocab_size,
        num_classes=train_dataset.num_classes,
        T=torch.linspace(0, 20, 128, dtype=torch.float64)
    ).to(device)

    trainer = Trainer(
        model=model,
        lr=0.001,
        max_grad_norm=1.0,
        metric_interval=100,
        probe_ids=(12, 45, 78, 12),
        vis_n=500,
        output_dir="snapshots/{}".format(datetime.now().strftime("%Y%m%d_%H%M"))
    )

    print(f"Training on {device}")

    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=10
    )