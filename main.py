import time
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from simulator import Simulator
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import torch
from torch import nn
import tqdm

from simulator import Simulator
from trainable.embedded import EmbeddingOscillator
from dataset import train_loader, val_loader


# ==========================================
# CONFIGURATION
# ==========================================

VOCAB_SIZE = 8000
N = 128
T = 20
EPOCHS = 5
LR = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

t = torch.tensor(
    T,
    dtype=torch.float64,
    device=device
)

# ==========================================
# MODEL
# ==========================================

model = EmbeddingOscillator(
    vocab_size=VOCAB_SIZE
).to(device)

classifier = nn.Linear(
    2, 2,
    dtype=torch.float64
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam([
    *model.parameters(),
    *classifier.parameters()
], lr=LR)

# ==========================================
# FORWARD PASS
# ==========================================

def predict(ids):

    theta = model(ids, t)

    features = torch.stack([
        torch.sin(theta),
        torch.cos(theta)
    ]).reshape(1, 2)

    return classifier(features)

# ==========================================
# TRAINING / VALIDATION
# ==========================================

def run_epoch(loader, training=True):
    model.train(training)
    classifier.train(training)

    total_loss = 0
    count = 0

    metrics = {}

    y_true = []
    y_pred = []
    y_score = []

    with torch.set_grad_enabled(training):
        with tqdm.tqdm(loader) as pbar:
            for ids, label in pbar:

                ids = ids.to(device)
                label = label.to(device).reshape(1)

                if training:
                    optimizer.zero_grad()

                logits = predict(ids)

                loss = criterion(logits, label)

                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")

                if training:

                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True
                    )

                    optimizer.step()

                total_loss += loss.item()

                preds = logits.argmax(dim=1)

                total_loss += loss.item()
                count += 1

                preds = logits.argmax(dim=1)
                probs = torch.softmax(logits, dim=1)[:, 1]

                y_true.extend(label.detach().cpu().tolist())
                y_pred.extend(preds.detach().cpu().tolist())
                y_score.extend(probs.detach().cpu().tolist())


                metrics = {
                    "loss": total_loss / count,
                    "accuracy": accuracy_score(y_true, y_pred),
                    "f1": f1_score(
                        y_true, y_pred,
                        average="binary",
                        zero_division=0
                    ),
                    "auc": (
                        roc_auc_score(y_true, y_score)
                        if len(set(y_true)) > 1
                        else float("nan")
                    )
                }

                pbar.set_postfix({k: f"{v:.2f}" for k, v in metrics.items()})
                
    return metrics

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    history = []

    print(f"Training on {device}")

    for epoch in range(EPOCHS):

        probe_ids = torch.tensor([12, 45, 78, 12])

        VIS_N = 500

        with torch.no_grad():
            system = model.get_system(probe_ids)

        simulator = Simulator(
            system,
            N=VIS_N,
            dt=T / (VIS_N - 1)
        )

        simulator.update(VIS_N - 1)

        plt.show(block=False)

        train_scores  = run_epoch(
            train_loader, training=True,
        )

        val_scores = run_epoch(
            val_loader, training=False,
        )

        history.append({"epoch": epoch + 1, "mode": "train", **train_scores})
        history.append({"epoch": epoch + 1, "mode": "val", **val_scores})

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_scores["loss"]:.4f} | "
            f"Train acc: {train_scores["accuracy"]:.2%} | "
            f"Val loss: {val_scores["loss"]:.4f} | "
            f"Val acc: {val_scores["accuracy"]:.2%}"
        )

    # torch.save({
    #     "oscillator": model.state_dict(),
    #     "classifier": classifier.state_dict(),
    #     "history": history
    # }, "checkpoint.pt")