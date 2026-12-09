"""
export_samples.py
-----------------
Prépare un petit échantillon de PKLot (images + XML) dans un fichier ZIP,
pour mettre au point la localisation automatique des places.

Pour chaque site (PUCPR, UFPR04, UFPR05) : un jour de soleil, N_PER_SITE
images réparties sur toute la journée, avec leurs XML.

Résultat : results/echantillon_pklot.zip

Usage (depuis la racine du projet) :
    python src/export_samples.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKLOT_DIR = ROOT / "database" / "PKLot" / "PKLot"
OUT_ZIP = ROOT / "results" / "echantillon_pklot.zip"
N_PER_SITE = 30
WEATHER = "Sunny"


def main() -> None:
    OUT_ZIP.parent.mkdir(exist_ok=True)
    total = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for site_dir in sorted(p for p in PKLOT_DIR.iterdir() if p.is_dir()):
            weather_dir = site_dir / WEATHER
            if not weather_dir.exists():
                continue
            # le jour qui a le plus d'images avec XML
            days = sorted(d for d in weather_dir.iterdir() if d.is_dir())
            best_day = max(days, key=lambda d: len(list(d.glob("*.xml"))))
            images = sorted(p for p in best_day.glob("*.jpg") if p.with_suffix(".xml").exists())
            if not images:
                continue
            k = min(N_PER_SITE, len(images))
            chosen = [images[int(i * len(images) / k)] for i in range(k)]
            for img in chosen:
                zf.write(img, f"{site_dir.name}/{img.name}")
                zf.write(img.with_suffix(".xml"), f"{site_dir.name}/{img.with_suffix('.xml').name}")
            total += len(chosen)
            print(f"{site_dir.name:7s} : {best_day.name}, {len(chosen)} images sur {len(images)}")

    print(f"\n{total} images (+ XML) dans {OUT_ZIP}  ({OUT_ZIP.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
