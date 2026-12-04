"""
prepare_dataset.py
------------------
Construit le dataset d'entraînement du CNN à partir de PKLot.

Étapes :
1. Lit l'index results/pklot_index.csv (produit par build_index.py).
2. Écarte les images inutilisables :
     - XML absent ou illisible ;
     - images presque non annotées (plus de MAX_UNKNOWN places sans état).
3. Sépare les DATES (pas les images) en train / val / test, pour chaque
   couple (site, météo). Toutes les images d'un même jour vont donc dans
   le même ensemble : cela évite que le test contienne des images presque
   identiques à celles de l'entraînement.
4. Tire au hasard un nombre limité d'images par (ensemble, site, météo).
5. Découpe chaque place étiquetée (redressée, 64x64 pixels).
6. Équilibre libre / occupée dans chaque (ensemble, site, météo).
7. Enregistre les vignettes dans database/patches/<split>/<classe>/ et
   la liste complète dans results/patches_index.csv.

Usage (depuis la racine du projet) :
    python src/prepare_dataset.py
"""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# ----------------------------------------------------------------------------
# Paramètres (à citer dans le rapport)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "results" / "pklot_index.csv"
OUT_DIR = ROOT / "database" / "patches"
OUT_CSV = ROOT / "results" / "patches_index.csv"

SEED = 42                     # graine aléatoire : résultats reproductibles
PATCH_SIZE = 64               # taille des vignettes (pixels)
MAX_UNKNOWN = 10              # au-delà, l'image est considérée non annotée
VAL_RATIO, TEST_RATIO = 0.15, 0.15   # proportion de DATES en val et test
IMAGES_PER_GROUP = {"train": 150, "val": 40, "test": 40}
CLASSES = {0: "libre", 1: "occupee"}


# ----------------------------------------------------------------------------
# Lecture des annotations
# ----------------------------------------------------------------------------
def read_spaces(xml_path: Path) -> list[dict]:
    """Places étiquetées d'un XML : id, label (0/1), contour (Nx2)."""
    spaces = []
    for space in ET.parse(xml_path).getroot().iter("space"):
        occ = space.get("occupied")
        if occ not in ("0", "1"):
            continue                      # place sans état : ignorée
        contour = space.find("contour")
        if contour is None:
            continue
        pts = [(float(p.get("x")), float(p.get("y"))) for p in contour.iter("point")]
        if len(pts) < 3:
            continue
        spaces.append({"id": space.get("id"), "label": int(occ),
                       "contour": np.array(pts, dtype=np.float32)})
    return spaces


# ----------------------------------------------------------------------------
# Découpage d'une place (réutilisé plus tard par le système complet)
# ----------------------------------------------------------------------------
def order_quad(pts: np.ndarray) -> np.ndarray:
    """Range 4 points dans l'ordre : haut-gauche, haut-droite, bas-droite, bas-gauche."""
    c = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(angles)]                 # ordre circulaire
    start = np.argmin(pts.sum(axis=1))            # point le plus en haut à gauche
    return np.roll(pts, -start, axis=0)


def crop_space(img: np.ndarray, contour: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    """
    Extrait une place et la redresse (transformation de perspective).
    La vignette est toujours orientée « en hauteur » puis redimensionnée en size x size.
    """
    if len(contour) == 4:
        quad = order_quad(contour)
    else:                                          # contour irrégulier : rectangle englobant
        quad = order_quad(cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float32))

    w = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2])))
    h = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    w, h = max(w, 2), max(h, 2)

    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    patch = cv2.warpPerspective(img, M, (w, h))
    if w > h:                                      # orientation homogène
        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------
# Séparation par date
# ----------------------------------------------------------------------------
def split_dates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Ajoute une colonne 'split' : chaque date d'un (site, météo) va dans un seul ensemble."""
    df = df.copy()
    df["split"] = ""
    for (site, weather), g in df.groupby(["site", "weather"]):
        dates = np.array(sorted(g["date"].unique()))
        rng.shuffle(dates)
        n = len(dates)
        n_test = max(1, round(TEST_RATIO * n))
        n_val = max(1, round(VAL_RATIO * n))
        test_d = set(dates[:n_test])
        val_d = set(dates[n_test:n_test + n_val])
        for d in dates:
            split = "test" if d in test_d else "val" if d in val_d else "train"
            df.loc[(df.site == site) & (df.weather == weather) & (df.date == d), "split"] = split
    return df


def read_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1-2. Index + filtrage ---------------------------------------------------
    df = pd.read_csv(INDEX_CSV)
    n0 = len(df)
    df = df[(df.xml_ok == 1) & (df.n_unknown <= MAX_UNKNOWN)]
    print(f"Images utilisables : {len(df)} / {n0} "
          f"({n0 - len(df)} écartées : XML absent ou > {MAX_UNKNOWN} places sans état)")

    # 3. Séparation par date ----------------------------------------------------
    df = split_dates(df, rng)
    dates_table = df.groupby(["site", "weather", "split"])["date"].nunique().unstack(fill_value=0)
    print("\nNombre de DATES par ensemble :")
    print(dates_table[["train", "val", "test"]])

    # 4. Tirage des images -----------------------------------------------------
    chosen = []
    for (split, site, weather), g in df.groupby(["split", "site", "weather"]):
        k = min(IMAGES_PER_GROUP[split], len(g))
        chosen.append(g.sample(n=k, random_state=int(rng.integers(1_000_000))))
    chosen = pd.concat(chosen)
    print(f"\nImages tirées pour le découpage : {len(chosen)}")

    # 5. Liste des places étiquetées (lecture des XML seulement) ----------------
    rows = []
    for _, r in tqdm(chosen.iterrows(), total=len(chosen), desc="Lecture des XML"):
        xml_path = (ROOT / r.image).with_suffix(".xml")
        for s in read_spaces(xml_path):
            rows.append({
                "split": r.split, "site": r.site, "weather": r.weather, "date": r.date,
                "image": r.image, "space_id": s["id"], "label": s["label"],
                "contour": s["contour"],
            })
    spaces = pd.DataFrame(rows)

    # 6. Équilibrage libre / occupée par (split, site, météo) ------------------
    balanced = []
    for _, g in spaces.groupby(["split", "site", "weather"]):
        if g["label"].nunique() < 2:
            continue
        n_min = g["label"].value_counts().min()
        for _, gc in g.groupby("label"):
            balanced.append(gc.sample(n=n_min, random_state=int(rng.integers(1_000_000))))
    patches = pd.concat(balanced).reset_index(drop=True)

    # 7. Découpage et enregistrement (chaque image n'est ouverte qu'une fois) ---
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    patches["path"] = ""
    for image, g in tqdm(patches.groupby("image"), desc="Découpage"):
        img = read_image(ROOT / image)
        if img is None:
            continue
        for i, r in g.iterrows():
            folder = OUT_DIR / r.split / CLASSES[r.label]
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / f"{r.site}_{r.weather}_{Path(image).stem}_{r.space_id}.jpg"
            cv2.imencode(".jpg", crop_space(img, r.contour))[1].tofile(str(out))
            patches.at[i, "path"] = out.relative_to(ROOT).as_posix()
    patches = patches[patches["path"] != ""]
    patches.drop(columns="contour").to_csv(OUT_CSV, index=False)

    # Résumé ---------------------------------------------------------------------
    summary = patches.groupby(["split", "weather", "label"]).size().unstack(fill_value=0)
    summary.columns = [CLASSES[c] for c in summary.columns]
    print("\nVignettes par ensemble et météo (après équilibrage) :")
    print(summary)
    print("\nTotal par ensemble :")
    print(patches["split"].value_counts()[["train", "val", "test"]])
    print(f"\nVignettes : {OUT_DIR}")
    print(f"Liste     : {OUT_CSV}")


if __name__ == "__main__":
    main()