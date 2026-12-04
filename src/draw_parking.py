"""
draw_parking.py
---------------
Vérification visuelle des annotations PKLot (vérité terrain).

Lit une image PKLot et son fichier XML, puis dessine le contour de chaque
place : vert = libre, rouge = occupée, jaune = état non annoté.
Le numéro de la place est écrit au centre. L'image annotée est enregistrée
dans results/ et un résumé est affiché dans le terminal.

Usage (depuis la racine du projet) :
    python src/draw_parking.py
    python src/draw_parking.py --image chemin/vers/image.jpg
"""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

# Racine du projet = dossier parent de src/
ROOT = Path(__file__).resolve().parent.parent

DEFAULT_IMAGE = (
    ROOT / "database" / "PKLot" / "PKLot" / "PUCPR" / "Sunny"
    / "2012-09-11" / "2012-09-11_15_16_58.jpg"
)

# Couleurs OpenCV au format BGR
GREEN = (0, 200, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)


def read_image(path: Path) -> np.ndarray:
    """Lecture robuste (fonctionne aussi avec des chemins Windows accentués)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {path}")
    return img


def parse_spaces(xml_path: Path) -> list[dict]:
    """Retourne la liste des places : id, état (0/1/None), contour (N×2)."""
    root = ET.parse(xml_path).getroot()
    spaces = []
    for space in root.iter("space"):
        occ = space.get("occupied")
        state = int(occ) if occ in ("0", "1") else None

        pts = [
            (int(float(p.get("x"))), int(float(p.get("y"))))
            for p in space.find("contour").iter("point")
        ] if space.find("contour") is not None else []

        spaces.append({
            "id": space.get("id"),
            "state": state,
            "contour": np.array(pts, dtype=np.int32),
        })
    return spaces


def draw(img: np.ndarray, spaces: list[dict]) -> np.ndarray:
    out = img.copy()
    for s in spaces:
        if len(s["contour"]) < 3:
            continue
        color = {0: GREEN, 1: RED}.get(s["state"], YELLOW)
        cv2.polylines(out, [s["contour"]], isClosed=True, color=color, thickness=2)
        cx, cy = s["contour"].mean(axis=0).astype(int)
        cv2.putText(out, str(s["id"]), (cx - 8, cy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    img_path = args.image.resolve()
    xml_path = img_path.with_suffix(".xml")
    if not xml_path.exists():
        raise FileNotFoundError(f"XML introuvable : {xml_path}")

    img = read_image(img_path)
    spaces = parse_spaces(xml_path)

    n_free = sum(s["state"] == 0 for s in spaces)
    n_occ = sum(s["state"] == 1 for s in spaces)
    n_unk = sum(s["state"] is None for s in spaces)
    n_nocontour = sum(len(s["contour"]) < 3 for s in spaces)

    out = draw(img, spaces)
    legend = f"Libres: {n_free}  Occupees: {n_occ}  Inconnues: {n_unk}"
    cv2.rectangle(out, (5, 5), (470, 35), (0, 0, 0), -1)
    cv2.putText(out, legend, (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"draw_{img_path.stem}.jpg"
    ok, buf = cv2.imencode(".jpg", out)
    buf.tofile(str(out_path))

    print(f"Image        : {img_path.name}  ({img.shape[1]}x{img.shape[0]})")
    print(f"Places       : {len(spaces)}")
    print(f"  libres     : {n_free}")
    print(f"  occupées   : {n_occ}")
    print(f"  inconnues  : {n_unk}")
    print(f"  sans contour : {n_nocontour}")
    print(f"Résultat enregistré : {out_path}")


if __name__ == "__main__":
    main()