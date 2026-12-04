"""
evaluate_cnn.py
---------------
Évalue le CNN entraîné (models/cnn_best.pt) sur l'ensemble de TEST,
jamais utilisé pendant l'entraînement.

Calcule, pour l'ensemble du test puis par météo et par site :
    accuracy, précision, rappel, F1  (classe positive = "occupee")
et produit :
    results/cnn_test_metrics.csv       tableau des métriques
    results/cnn_test_predictions.csv   prédiction de chaque vignette (pour l'analyse des erreurs)
    results/cnn_matrices_confusion.png matrices de confusion (global + par météo)
    results/cnn_erreurs.png            exemples de vignettes mal classées
Mesure aussi la vitesse du CNN seul (vignettes / seconde).

Usage (depuis la racine du projet) :
    python src/evaluate_cnn.py
    python src/evaluate_cnn.py --model models/cnn_best_test_rapide.pt
"""

import argparse
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import CLASSES, ParkingCNN
from train_cnn import PatchDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "results" / "patches_index.csv"
WEATHER_FR = {"Sunny": "Soleil", "Cloudy": "Nuageux", "Rainy": "Pluie"}


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "rappel": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_confusion(ax, y_true, y_pred, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], CLASSES)
    ax.set_yticks([0, 1], CLASSES)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluation du CNN sur l'ensemble de test")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "cnn_best.pt")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    # Modèle ------------------------------------------------------------------
    ckpt = torch.load(args.model, map_location="cpu")
    model = ParkingCNN()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Modèle : {args.model.name} (époque {ckpt['epoch']}, "
          f"accuracy validation {ckpt['val_acc']:.4f})")

    # Données de test -----------------------------------------------------------
    df = pd.read_csv(INDEX_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    loader = DataLoader(PatchDataset(test_df), batch_size=args.batch,
                        shuffle=False, num_workers=0)
    print(f"Vignettes de test : {len(test_df)}")

    # Prédictions -----------------------------------------------------------------
    probs, model_time = [], 0.0
    with torch.no_grad():
        for x, _ in tqdm(loader, desc="Prédiction"):
            t0 = time.perf_counter()
            p = torch.softmax(model(x), dim=1)[:, 1]
            model_time += time.perf_counter() - t0
            probs.append(p.numpy())
    test_df["prob_occupee"] = np.concatenate(probs)
    test_df["pred"] = (test_df["prob_occupee"] >= 0.5).astype(int)

    # Métriques -------------------------------------------------------------------
    y, p = test_df["label"].values, test_df["pred"].values
    rows = [{"groupe": "GLOBAL", **compute_metrics(y, p)}]
    for weather, g in test_df.groupby("weather"):
        rows.append({"groupe": f"météo : {WEATHER_FR.get(weather, weather)}",
                     **compute_metrics(g["label"], g["pred"])})
    for site, g in test_df.groupby("site"):
        rows.append({"groupe": f"site : {site}", **compute_metrics(g["label"], g["pred"])})
    res = pd.DataFrame(rows)
    res[["accuracy", "precision", "rappel", "f1"]] = res[
        ["accuracy", "precision", "rappel", "f1"]].round(4)

    out_dir = ROOT / "results"
    res.to_csv(out_dir / "cnn_test_metrics.csv", index=False)
    test_df.to_csv(out_dir / "cnn_test_predictions.csv", index=False)

    pd.set_option("display.width", 120)
    print("\n=== Résultats du CNN sur le TEST (classe positive : occupee) ===")
    print(res.to_string(index=False))

    n_err = int((y != p).sum())
    print(f"\nErreurs : {n_err} / {len(y)}")
    print(f"Vitesse du CNN seul : {len(y) / model_time:.0f} vignettes/s")

    # Matrices de confusion -------------------------------------------------------
    weathers = [w for w in ["Sunny", "Cloudy", "Rainy"] if w in set(test_df["weather"])]
    fig, axes = plt.subplots(1, 1 + len(weathers), figsize=(4 * (1 + len(weathers)), 4))
    plot_confusion(axes[0], y, p, "Global")
    for ax, w in zip(axes[1:], weathers):
        g = test_df[test_df["weather"] == w]
        plot_confusion(ax, g["label"], g["pred"], WEATHER_FR[w])
    fig.tight_layout()
    fig.savefig(out_dir / "cnn_matrices_confusion.png", dpi=150)
    plt.close(fig)

    # Exemples d'erreurs -----------------------------------------------------------
    errors = test_df[test_df["label"] != test_df["pred"]]
    if len(errors) > 0:
        sample = errors.sample(n=min(24, len(errors)), random_state=42)
        fig, axes = plt.subplots(4, 6, figsize=(12, 9))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (_, r) in zip(axes.ravel(), sample.iterrows()):
            img = cv2.imdecode(np.fromfile(str(ROOT / r["path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(f"réel : {CLASSES[r['label']]}\n"
                         f"{WEATHER_FR.get(r['weather'], r['weather'])} "
                         f"p={r['prob_occupee']:.2f}", fontsize=8)
        fig.suptitle("Exemples de vignettes mal classées par le CNN")
        fig.tight_layout()
        fig.savefig(out_dir / "cnn_erreurs.png", dpi=150)
        plt.close(fig)

    print("\nFichiers produits dans results/ :")
    print("  cnn_test_metrics.csv, cnn_test_predictions.csv,")
    print("  cnn_matrices_confusion.png, cnn_erreurs.png")


if __name__ == "__main__":
    main()
