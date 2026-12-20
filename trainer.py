from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score
)

from simulator import Simulator


class Trainer:

    def __init__(
        self,
        model,
        lr=0.001,
        max_grad_norm=1.0,
        metric_interval=100,
        probe_ids=(12, 45, 78, 12),
        vis_n=500,
        output_dir="snapshots"
    ):

        self.model = model
        self.device = next(model.parameters()).device

        self.max_grad_norm = max_grad_norm
        self.metric_interval = metric_interval

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr
        )

        self.history = []

        self.probe_ids = torch.tensor(probe_ids)
        self.vis_n = vis_n

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================
    # METRICS
    # ==========================================

    def compute_metrics(
        self, loss, y_true, y_pred, y_score
    ):

        n_classes = self.model.num_classes

        if len(set(y_true)) != n_classes:
            auc = float("nan")

        elif n_classes == 2:
            auc = roc_auc_score(
                y_true,
                np.asarray(y_score)[:, 1]
            )

        else:
            auc = roc_auc_score(
                y_true,
                y_score,
                multi_class="ovr"
            )

        return {
            "loss": loss,

            "accuracy": accuracy_score(
                y_true, y_pred
            ),

            "f1": f1_score(
                y_true, y_pred,
                average="binary" if n_classes == 2 else "macro",
                zero_division=0
            ),

            "auc": auc
        }

    # ==========================================
    # TRAINING / VALIDATION
    # ==========================================

    def run_epoch(self, loader, training=True):

        self.model.train(training)

        total_loss = 0.0
        count = 0

        y_true = []
        y_pred = []
        y_score = []

        mode = "train" if training else "val"

        with torch.set_grad_enabled(training):

            with tqdm(loader, desc=mode) as pbar:

                for ids, label in pbar:

                    ids = [seq.to(self.device) for seq in ids]
                    label = label.to(self.device).reshape(-1)

                    out = [
                        self.model(seq.to(self.device))
                        for seq in ids
                    ]

                    logits = torch.stack(out, dim=0)

                    loss = self.criterion(logits, label)

                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            "Non-finite loss"
                        )

                    if training:

                        loss.backward()

                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            max_norm=self.max_grad_norm,
                            error_if_nonfinite=True
                        )

                        self.optimizer.step()

                    total_loss += loss.item() * label.numel()
                    count += label.numel()

                    preds = logits.detach().argmax(dim=1)
                    probs = logits.detach().softmax(dim=1)

                    y_true.extend(label.cpu().tolist())
                    y_pred.extend(preds.cpu().tolist())
                    y_score.extend(probs.cpu().tolist())

                    if (
                        count % self.metric_interval == 0
                        or count == len(loader)
                    ):

                        metrics = self.compute_metrics(
                            total_loss / count,
                            y_true,
                            y_pred,
                            y_score
                        )

                        pbar.set_postfix({
                            k: f"{v:.4f}"
                            for k, v in metrics.items()
                        })

        return metrics

    # ==========================================
    # VISUALIZATION
    # ==========================================

    @torch.no_grad()
    def save_dashboard(self, epoch):

        system = self.model.oscillator.get_system(
            self.probe_ids
        )
        
        t = self.model.t
        if torch.is_tensor(t):
            T = t.item() if t.numel() == 1 else t.max().item()
        else:
            T = float(t)

        simulator = Simulator(
            system,
            N=self.vis_n,
            dt=T / (self.vis_n - 1)
        )

        simulator.update(self.vis_n - 1)
        simulator.update_training(self.history)

        simulator.fig.savefig(
            self.output_dir / f"epoch_{epoch:03d}.png",
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(simulator.fig)

    # ==========================================
    # CHECKPOINT
    # ==========================================

    def save_checkpoint(self, epoch):

        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "history": self.history
        }, self.output_dir / "checkpoint.pt")

    # ==========================================
    # FIT
    # ==========================================

    def fit(self, train_loader, val_loader, epochs=5):

        for epoch in range(1, epochs + 1):

            train_scores = self.run_epoch(
                train_loader,
                training=True
            )

            val_scores = self.run_epoch(
                val_loader,
                training=False
            )

            self.history.append({
                "epoch": epoch,
                "mode": "train",
                **train_scores
            })

            self.history.append({
                "epoch": epoch,
                "mode": "val",
                **val_scores
            })

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train loss: {train_scores['loss']:.4f} | "
                f"Train acc: {train_scores['accuracy']:.2%} | "
                f"Val loss: {val_scores['loss']:.4f} | "
                f"Val acc: {val_scores['accuracy']:.2%}"
            )

            self.save_dashboard(epoch)
            self.save_checkpoint(epoch)

        return self.history