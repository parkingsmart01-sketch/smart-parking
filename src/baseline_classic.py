"""
baseline_classic.py
-------------------
Méthode classique de référence (sans apprentissage profond) : densité de contours.

Pour chaque vignette :
    1. niveaux de gris + léger flou (réduit le bruit) ;
    2. détection des contours avec Canny ;
    3. on ignore une bordure (MARGIN) pour ne pas compter le marquage au sol ;
    4. densité = proportion de pixels de contour.
Une voiture produit beaucoup de contours, un sol vide très peu :
    densité >= seuil  ->  "occupee", sinon "libre".

Le seuil est choisi sur l'ensemble de VALIDATION (meilleur F1), puis la méthode
est évaluée sur le même ensemble de TEST que le CNN.

Fichiers produits dans results/ :
    classic_test_metrics.csv          métriques (global, par météo, par site)
    classic_matrices_confusion.png    matrices de confusion
    classic_histogramme.png           distribution de la densité de contours + seuil
    comparaison_cnn_classique.csv     F1 du CNN vs méthode classique (si evaluate_cnn.py a été lancé)

Usage (depuis la racine du projet) :
    python src/baseline_classic.py
"""

import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "results" / "patches_index.csv"
OUT_DIR = ROOT / "results"

CANNY_LOW, CANNY_HIGH = 50, 150       # seuils de Canny
MARGIN = 0.10                         # 10 % de bordure ignorée de chaque côté
CLASSES = ["libre", "occupee"]
WEATHER_FR = {"Sunny": "Soleil", "Cloudy": "Nuageux", "Rainy": "Pluie"}


def edge_density(patch_bgr: np.ndarray) -> float:
    """Proportion de pixels de contour dans la partie centrale de la vignette."""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    h, w = edges.shape
    my, mx = int(MARGIN * h), int(MARGIN * w)
    center = edges[my:h - my, mx:w - mx]
    return float((center > 0).mean())


def compute_densities(df: pd.DataFrame, desc: str) -> tuple[np.ndarray, float]:
    """Densité de chaque vignette. Retourne aussi le temps de calcul pur (sans lecture disque)."""
    values, compute_time = [], 0.0
    for path in tqdm(df["path"], desc=desc):
        img = cv2.imdecode(np.fromfile(str(ROOT / path), dtype=np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        values.append(edge_density(img))
        compute_time += time.perf_counter() - t0
    return np.array(values), compute_time


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Teste des seuils candidats et garde celui qui maximise le F1."""
    candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 501)))
    best_t, best_f1 = candidates[0], -1.0
    for t in candidates:
        f1 = f1_score(labels, (scores >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return float(best_t), float(best_f1)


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
    ax.imshow(cm, cmap="Oranges")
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
    df = pd.read_csv(INDEX_CSV)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # 1. Choix du seuil sur la validation ------------------------------------------
    val_scores, _ = compute_densities(val_df, "Validation")
    threshold, val_f1 = best_threshold(val_scores, val_df["label"].values)
    print(f"\nSeuil choisi sur la validation : densité >= {threshold:.4f}  (F1 val = {val_f1:.4f})")

    # Histogramme (figure pour le rapport)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, max(val_scores.max(), 1e-3), 60)
    for lab, color in [(0, "tab:green"), (1, "tab:red")]:
        ax.hist(val_scores[val_df["label"].values == lab], bins=bins, alpha=0.6,
                color=color, label=CLASSES[lab])
    ax.axvline(threshold, color="black", linestyle="--", label=f"seuil = {threshold:.3f}")
    ax.set_xlabel("Densité de contours (proportion de pixels)")
    ax.set_ylabel("Nombre de vignettes")
    ax.set_title("Densité de contours sur la validation")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "classic_histogramme.png", dpi=150)
    plt.close(fig)

    # 2. Évaluation sur le test ---------------------------------------------------
    test_scores, compute_time = compute_densities(test_df, "Test")
    test_df["densite"] = test_scores
    test_df["pred"] = (test_scores >= threshold).astype(int)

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
    res.to_csv(OUT_DIR / "classic_test_metrics.csv", index=False)

    pd.set_option("display.width", 120)
    print("\n=== Méthode classique (densité de contours) sur le TEST ===")
    print(res.to_string(index=False))
    print(f"\nErreurs : {int((y != p).sum())} / {len(y)}")
    print(f"Vitesse de la méthode seule : {len(y) / compute_time:.0f} vignettes/s")

    # Matrices de confusion
    weathers = [w for w in ["Sunny", "Cloudy", "Rainy"] if w in set(test_df["weather"])]
    fig, axes = plt.subplots(1, 1 + len(weathers), figsize=(4 * (1 + len(weathers)), 4))
    plot_confusion(axes[0], y, p, "Global")
    for ax, w in zip(axes[1:], weathers):
        g = test_df[test_df["weather"] == w]
        plot_confusion(ax, g["label"], g["pred"], WEATHER_FR[w])
    fig.suptitle("Méthode classique (densité de contours)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "classic_matrices_confusion.png", dpi=150)
    plt.close(fig)

    # 3. Comparaison avec le CNN --------------------------------------------------
    cnn_csv = OUT_DIR / "cnn_test_metrics.csv"
    if cnn_csv.exists():
        cnn = pd.read_csv(cnn_csv)[["groupe", "accuracy", "f1"]]
        comp = cnn.merge(res[["groupe", "accuracy", "f1"]], on="groupe",
                         suffixes=("_cnn", "_classique"))
        comp["gain_f1"] = (comp["f1_cnn"] - comp["f1_classique"]).round(4)
        comp.to_csv(OUT_DIR / "comparaison_cnn_classique.csv", index=False)
        print("\n=== Comparaison CNN / méthode classique (TEST) ===")
        print(comp.to_string(index=False))

    print("\nFichiers produits dans results/ :")
    print("  classic_test_metrics.csv, classic_matrices_confusion.png,")
    print("  classic_histogramme.png, comparaison_cnn_classique.csv")


if __name__ == "__main__":
    main()
