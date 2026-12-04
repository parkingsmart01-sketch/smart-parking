"""
train_cnn.py
------------
Entraîne le CNN (model.py) sur les vignettes produites par prepare_dataset.py.

- Entraînement sur l'ensemble "train", avec augmentation de données
  (retournements, variations de luminosité / contraste / saturation)
  pour mieux résister aux changements de météo.
- À la fin de chaque époque : mesure sur l'ensemble "val".
- Le meilleur modèle (meilleure accuracy en validation) est enregistré
  dans models/cnn_best.pt.
- Historique : results/train_history.csv et results/courbes_apprentissage.png.
- L'ensemble "test" n'est PAS utilisé ici (voir evaluate_cnn.py).

Usage (depuis la racine du projet) :
    python src/train_cnn.py --subset 2000 --epochs 1   # test rapide (1-2 min)
    python src/train_cnn.py                            # entraînement complet
"""

import argparse
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from model import ParkingCNN, count_parameters, to_tensor

matplotlib.use("Agg")                 # pas de fenêtre : on enregistre l'image
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "results" / "patches_index.csv"
MODELS_DIR = ROOT / "models"
SEED = 42


class PatchDataset(Dataset):
    """Lit les vignettes sur le disque à la demande."""

    def __init__(self, df: pd.DataFrame, augment: bool = False) -> None:
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        ]) if augment else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        data = np.fromfile(str(ROOT / self.paths[i]), dtype=np.uint8)
        x = to_tensor(cv2.imdecode(data, cv2.IMREAD_COLOR))
        if self.augment is not None:
            x = self.augment(x)
        return x, self.labels[i]


def run_epoch(model, loader, criterion, optimizer=None, desc=""):
    """Une passe sur les données. Entraîne si un optimizer est fourni. Retourne (loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, desc=desc, leave=False):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def save_curves(hist: pd.DataFrame, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(hist["epoch"], hist["train_loss"], "o-", label="train")
    ax1.plot(hist["epoch"], hist["val_loss"], "o-", label="validation")
    ax1.set_xlabel("Époque"); ax1.set_ylabel("Perte (loss)"); ax1.set_title("Perte"); ax1.legend()
    ax2.plot(hist["epoch"], hist["train_acc"], "o-", label="train")
    ax2.plot(hist["epoch"], hist["val_acc"], "o-", label="validation")
    ax2.set_xlabel("Époque"); ax2.set_ylabel("Accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement du CNN libre / occupée")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--subset", type=int, default=0,
                        help="si > 0 : n'utilise que N vignettes de train (test rapide)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(INDEX_CSV)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    if args.subset > 0:
        train_df = train_df.sample(n=min(args.subset, len(train_df)), random_state=SEED)
        val_df = val_df.sample(n=min(args.subset // 4, len(val_df)), random_state=SEED)

    train_loader = DataLoader(PatchDataset(train_df, augment=True),
                              batch_size=args.batch, shuffle=True, num_workers=0)
    val_loader = DataLoader(PatchDataset(val_df), batch_size=args.batch,
                            shuffle=False, num_workers=0)

    model = ParkingCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max",
                                                           factor=0.5, patience=1)

    MODELS_DIR.mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    suffix = "_test_rapide" if args.subset > 0 else ""
    best_path = MODELS_DIR / f"cnn_best{suffix}.pt"

    print(f"Vignettes : train {len(train_df)}, val {len(val_df)}")
    print(f"Paramètres du CNN : {count_parameters(model):,}".replace(",", " "))
    print(f"Époques : {args.epochs}, batch : {args.batch}, lr : {args.lr}\n")

    history, best_acc = [], 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer,
                                    desc=f"Époque {epoch} - train")
        va_loss, va_acc = run_epoch(model, val_loader, criterion, desc=f"Époque {epoch} - val")
        scheduler.step(va_acc)
        dt = time.time() - t0

        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model_state": model.state_dict(), "epoch": epoch,
                        "val_acc": va_acc}, best_path)
            mark = "  <- meilleur modèle enregistré"

        print(f"Époque {epoch:2d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {dt:.0f} s{mark}")
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": dt})

    hist = pd.DataFrame(history)
    hist.to_csv(ROOT / "results" / f"train_history{suffix}.csv", index=False)
    save_curves(hist, ROOT / "results" / f"courbes_apprentissage{suffix}.png")

    print(f"\nMeilleure accuracy en validation : {best_acc:.4f}")
    print(f"Modèle      : {best_path}")
    print(f"Historique  : results/train_history{suffix}.csv")
    print(f"Courbes     : results/courbes_apprentissage{suffix}.png")


if __name__ == "__main__":
    main()
