"""
show_classic_steps.py
---------------------
Figure pédagogique : montre les étapes de la méthode classique
(densité de contours) sur quelques vignettes réelles du TEST.

Colonnes : vignette | niveaux de gris + flou | contours de Canny |
           zone centrale utilisée (bordure 10 % ignorée)
Lignes   : N_PER_CLASS vignettes libres puis N_PER_CLASS occupées,
           avec la densité et la décision de la méthode.

Résultat : results/classic_etapes.png

Usage (depuis la racine du projet) :
    python src/show_classic_steps.py
"""

from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from baseline_classic import CANNY_HIGH, CANNY_LOW, CLASSES, MARGIN, edge_density

matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.0651                    # seuil trouvé par baseline_classic.py
N_PER_CLASS = 4
SEED = 7


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "patches_index.csv")
    test = df[df["split"] == "test"]
    sample = pd.concat([
        test[test["label"] == lab].sample(n=N_PER_CLASS, random_state=SEED)
        for lab in (0, 1)
    ])

    fig, axes = plt.subplots(len(sample), 4, figsize=(8, 2.1 * len(sample)))
    titles = ["Vignette", "Gris + flou", "Contours (Canny)", "Zone utilisée"]
    for ax, t in zip(axes[0], titles):
        ax.set_title(t, fontsize=10)

    for row, (_, r) in zip(axes, sample.iterrows()):
        img = cv2.imdecode(np.fromfile(str(ROOT / r["path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)

        h, w = edges.shape
        my, mx = int(MARGIN * h), int(MARGIN * w)
        framed = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        framed[:my, :] = framed[:my, :] // 4          # bordure assombrie = ignorée
        framed[h - my:, :] = framed[h - my:, :] // 4
        framed[:, :mx] = framed[:, :mx] // 4
        framed[:, w - mx:] = framed[:, w - mx:] // 4
        cv2.rectangle(framed, (mx, my), (w - mx - 1, h - my - 1), (255, 200, 0), 1)

        d = edge_density(img)
        pred = int(d >= THRESHOLD)
        ok = "juste" if pred == r["label"] else "FAUX"

        row[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        row[1].imshow(gray, cmap="gray", vmin=0, vmax=255)
        row[2].imshow(edges, cmap="gray", vmin=0, vmax=255)
        row[3].imshow(framed)
        row[0].set_ylabel(f"réel : {CLASSES[r['label']]}", fontsize=9)
        row[3].set_xlabel(f"densité {d:.3f} -> {CLASSES[pred]} ({ok})", fontsize=8)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Méthode classique : densité de contours (seuil = {THRESHOLD})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = ROOT / "results" / "classic_etapes.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Figure enregistrée : {out}")


if __name__ == "__main__":
    main()
