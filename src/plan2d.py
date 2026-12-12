"""
plan2d.py
---------
Dessin du PLAN 2D vu de dessus du parking (exigence 3), à partir des places en
mètres (homographie) et de leur état.

    états : 0 = libre (vert), 1 = occupée (rouge), 2 = véhicule mal garé (orange),
            3 = réservée (bleu, utilisé par l'application web)

Utilisé par run_video.py (vidéo de démonstration caméra + plan) et par l'application Flask.

Test rapide (depuis la racine du projet) :
    python src/plan2d.py database/videos/parking_reel_places_auto.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLORS = {0: (80, 175, 76), 1: (54, 67, 244), 2: (0, 152, 255), 3: (229, 136, 30)}   # BGR
LABELS = {0: "libre", 1: "occupee", 2: "mal garee", 3: "reservee"}


def draw_plan(places_m, states, px_per_m=40, margin=1.5, title="Plan du parking"):
    """Retourne une image BGR du plan vu de dessus."""
    pts = np.concatenate([np.asarray(q, float) for q in places_m])
    x0, y0 = pts.min(axis=0) - margin
    x1, y1 = pts.max(axis=0) + margin
    w = int((x1 - x0) * px_per_m)
    h_plan = int((y1 - y0) * px_per_m)
    header, footer = 50, 50
    img = np.full((header + h_plan + footer, w, 3), 245, np.uint8)
    to_px = lambda q: ((np.asarray(q, float) - [x0, y0]) * px_per_m + [0, header]).astype(np.int32)

    cv2.rectangle(img, (0, header), (w - 1, header + h_plan), (200, 200, 200), 1)      # contour du plan
    for k, (q, s) in enumerate(zip(places_m, states)):
        p = to_px(q)
        cv2.fillPoly(img, [p], COLORS[int(s)])
        cv2.polylines(img, [p], True, (255, 255, 255), 3)                           # marquage blanc
        c = p.mean(axis=0).astype(int)
        txt = str(k + 1)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(img, txt, (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)

    n_free = int(sum(1 for s in states if s == 0))
    cv2.putText(img, f"{title}   -   libres : {n_free} / {len(states)}", (12, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 2, cv2.LINE_AA)
    x = 12
    for s in (0, 1, 2, 3):
        y = header + h_plan + 18
        cv2.rectangle(img, (x, y), (x + 22, y + 18), COLORS[s], -1)
        cv2.putText(img, LABELS[s], (x + 28, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        x += 28 + cv2.getTextSize(LABELS[s], cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 22
    cv2.putText(img, "camera", (w // 2 - 30, header + h_plan - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (120, 120, 120), 1, cv2.LINE_AA)
    return img


def side_by_side(camera_img, plan_img, height=720):
    """Image de démonstration : vue caméra à gauche, plan à droite (même hauteur)."""
    cam = cv2.resize(camera_img, (int(camera_img.shape[1] * height / camera_img.shape[0]), height))
    plan = cv2.resize(plan_img, (int(plan_img.shape[1] * height / plan_img.shape[0]), height))
    return np.hstack([cam, plan])


def main() -> None:
    parser = argparse.ArgumentParser(description="Dessin du plan 2D (test)")
    parser.add_argument("places", type=Path)
    args = parser.parse_args()
    data = json.loads(args.places.read_text(encoding="utf-8"))
    states = [k % 4 for k in range(len(data["places_metres"]))]          # couleurs de démonstration
    out = Path(__file__).resolve().parent.parent / "results" / "plan2d_test.png"
    cv2.imwrite(str(out), draw_plan(data["places_metres"], states))
    print(f"Plan enregistré : {out}")


if __name__ == "__main__":
    main()
