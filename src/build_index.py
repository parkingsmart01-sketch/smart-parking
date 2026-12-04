"""
build_index.py
--------------
Parcourt tout PKLot (PKLot/PKLot/<site>/<meteo>/<date>/*.jpg) et construit
un index CSV avec une ligne par image :

    site, weather, date, image, xml_ok, n_spaces, n_free, n_occupied, n_unknown

- xml_ok = 0 si le XML est absent ou illisible (image à ignorer).
- n_unknown = places sans attribut "occupied" (à exclure de l'entraînement).

Le CSV est enregistré dans results/pklot_index.csv et un résumé par
site / météo est affiché. Ce fichier est réutilisé par prepare_dataset.py.

Usage (depuis la racine du projet) :
    python src/build_index.py
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
PKLOT_DIR = ROOT / "database" / "PKLot" / "PKLot"
OUT_CSV = ROOT / "results" / "pklot_index.csv"


def count_spaces(xml_path: Path) -> tuple[int, int, int, int]:
    """Retourne (total, libres, occupées, inconnues). Lève une exception si XML illisible."""
    root = ET.parse(xml_path).getroot()
    free = occ = unk = 0
    for space in root.iter("space"):
        v = space.get("occupied")
        if v == "0":
            free += 1
        elif v == "1":
            occ += 1
        else:
            unk += 1
    return free + occ + unk, free, occ, unk


def main() -> None:
    if not PKLOT_DIR.exists():
        raise FileNotFoundError(f"Dossier introuvable : {PKLOT_DIR}")

    images = sorted(PKLOT_DIR.glob("*/*/*/*.jpg"))
    print(f"{len(images)} images trouvées dans {PKLOT_DIR}")

    rows = []
    for img in tqdm(images, desc="Lecture des XML"):
        date_dir, weather_dir, site_dir = img.parent, img.parent.parent, img.parent.parent.parent
        row = {
            "site": site_dir.name,
            "weather": weather_dir.name,
            "date": date_dir.name,
            "image": img.relative_to(ROOT).as_posix(),
            "xml_ok": 0, "n_spaces": 0, "n_free": 0, "n_occupied": 0, "n_unknown": 0,
        }
        xml_path = img.with_suffix(".xml")
        if xml_path.exists():
            try:
                total, free, occ, unk = count_spaces(xml_path)
                row.update(xml_ok=1, n_spaces=total, n_free=free,
                           n_occupied=occ, n_unknown=unk)
            except ET.ParseError:
                pass
        rows.append(row)

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    ok = df[df["xml_ok"] == 1]
    summary = ok.groupby(["site", "weather"]).agg(
        jours=("date", "nunique"),
        images=("image", "count"),
        libres=("n_free", "sum"),
        occupees=("n_occupied", "sum"),
        inconnues=("n_unknown", "sum"),
    )
    summary["%occ"] = (100 * summary["occupees"]
                       / (summary["libres"] + summary["occupees"])).round(1)

    pd.set_option("display.width", 120)
    print("\n=== Résumé par site et météo (images avec XML valide) ===")
    print(summary)
    print("\nTotal places étiquetées :", int(ok["n_free"].sum() + ok["n_occupied"].sum()))
    print("Images sans XML ou XML illisible :", int((df["xml_ok"] == 0).sum()))
    print(f"\nIndex enregistré : {OUT_CSV}")


if __name__ == "__main__":
    main()