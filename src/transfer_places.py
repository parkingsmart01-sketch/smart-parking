"""
transfer_places.py
------------------
Reporte un plan de places (en MÈTRES, trouvé automatiquement sur une autre vidéo du
même parking) dans l'image d'une nouvelle caméra, grâce à la calibration de celle-ci.

Pourquoi : le plan du parking ne change pas quand la caméra bouge. Il suffit de le
localiser une fois sur une vidéo où le marquage est bien visible, puis de le reporter
avec l'homographie de chaque nouvelle position de caméra (calibration). Utile quand le
marquage est illisible sur la nouvelle vidéo (plein soleil, image surexposée).

Condition : les deux calibrations utilisent le MÊME repère en mètres (mêmes lignes de
séparation pour x = 0, 2,5, 5, ... et même ligne centrale).

Usage (depuis la racine du projet) :
    python src/transfer_places.py database/videos/parking_1voiture_places_auto.json database/videos/parking_vide_calibration.json
Résultat : database/videos/<video cible>_places_plan.json + results/<video cible>_places_plan.jpg
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from homography import load_calibration, read_frame

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Report d'un plan de places (mètres) dans une autre caméra")
    parser.add_argument("places", type=Path, help="JSON de places contenant 'places_metres'")
    parser.add_argument("calibration", type=Path, help="calibration de la caméra cible")
    args = parser.parse_args()

    src_path = args.places if args.places.is_absolute() else ROOT / args.places
    cal_path = args.calibration if args.calibration.is_absolute() else ROOT / args.calibration
    src = json.loads(src_path.read_text(encoding="utf-8"))
    calib = load_calibration(cal_path)
    Hinv = np.linalg.inv(np.array(calib["H"], float))
    video = cal_path.parent / calib["video"]
    frame = read_frame(video, calib.get("frame", 0))
    h, w = frame.shape[:2]

    places_img, places_m = [], []
    for q in src["places_metres"]:
        q = np.float32(q)
        p = cv2.perspectiveTransform(q.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        c = p.mean(axis=0)
        if 0 <= c[0] < w and 0 <= c[1] < h:          # place visible dans la nouvelle image
            places_img.append(p); places_m.append(q)

    out = video.with_name(video.stem + "_places_plan.json")
    out.write_text(json.dumps({
        "video": video.name, "frame": calib.get("frame", 0), "width": w, "height": h,
        "methode": f"plan en mètres reporté depuis {src.get('video', src_path.name)} (homographie de la caméra cible)",
        "places": [p.round(1).tolist() for p in places_img],
        "places_metres": [q.round(3).tolist() for q in places_m],
    }, indent=1), encoding="utf-8")

    vis = frame.copy()
    for k, p in enumerate(places_img):
        cv2.polylines(vis, [p.astype(np.int32)], True, (0, 0, 255), 3)
        c = p.mean(axis=0).astype(int)
        cv2.putText(vis, str(k + 1), (c[0] - 10, c[1] + 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    cv2.imencode(".jpg", vis)[1].tofile(str(res / f"{video.stem}_places_plan.jpg"))
    print(f"Places reportées : {len(places_img)} sur {len(src['places_metres'])}")
    print(f"Places enregistrées : {out.relative_to(ROOT)}")
    print(f"Image : results/{video.stem}_places_plan.jpg")


if __name__ == "__main__":
    main()
