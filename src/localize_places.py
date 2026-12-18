"""
localize_places.py
------------------
Localisation AUTOMATIQUE des places (sans les dessiner à la main), sur la vue de dessus.

Principe :
    1. l'image de référence (parking peu occupé) est redressée en vue de dessus
       grâce à l'homographie (homography.py) : les lignes du marquage deviennent
       parallèles et l'espacement entre places devient constant (≈ 2,5 m) ;
    2. détection des segments de droite (LSD) dans la vue de dessus ; on garde les
       segments presque verticaux et assez longs : ce sont les séparateurs de places ;
    3. détection des grandes lignes transversales (bords des rangées) ;
    4. de part et d'autre de chaque ligne transversale, on ajuste une GRILLE régulière
       de largeur 2,5 m sur les séparateurs trouvés (vote sur la position modulo 2,5 m).
       Un séparateur caché par une voiture est ainsi « retrouvé » par la régularité ;
    5. chaque case de la grille entre deux séparateurs observés = une place ;
    6. les places sont reprojetées dans l'image (inverse de l'homographie).

Seule intervention manuelle : la calibration de la caméra (points de l'homographie).

Résultats :
    database/videos/<video>_places_auto.json  (même format que annotate_places.py,
                                               + coordonnées en mètres pour le plan)
    results/<video>_localisation_dessus.jpg   (vue de dessus avec les places)
    results/<video>_localisation_image.jpg    (image caméra avec les places)

Usage (depuis la racine du projet) :
    python src/localize_places.py database/videos/parking_reel_calibration.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

from homography import load_calibration, read_frame, top_view

ROOT = Path(__file__).resolve().parent.parent
S = 50                       # pixels par mètre dans la vue de dessus
X_RANGE, Y_RANGE = (-6, 20), (-6, 14)


def white_mask(top, valid):
    """Pixels du marquage : plus clairs que le sol autour (chapeau haut-de-forme), seuil d'Otsu."""
    g = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)   # image souvent surexposée
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (S // 2, S // 2)))
    th[valid < 255] = 0
    t, _ = cv2.threshold(th[valid == 255], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ((th > max(20, t)) * 255).astype(np.uint8)


def vertical_segments(top, valid, min_len=1.5, max_width=0.35):
    """Séparateurs (traits blancs presque verticaux) dans la vue de dessus : (x, y_debut, y_fin).
    On garde les traits blancs fins et longs : ouverture morphologique verticale du masque du
    marquage, puis composantes connexes."""
    m = white_mask(top, valid)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, S // 2)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, int(0.6 * S))))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    segs = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if h >= min_len * S and w <= max_width * S + 0.15 * h:   # fin (un peu incliné toléré)
            ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
            segs.append((float(x + np.median(xs)), float(y), float(y + h)))
    segs.sort(key=lambda s: s[0])
    return segs


def transverse_lines(top, valid, min_len=2.5):
    """Ordonnées (pixels) des grandes lignes horizontales de la vue de dessus."""
    g = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (S // 2, S // 2)))
    th[valid < 255] = 0
    t, _ = cv2.threshold(th[valid == 255], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hor = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (S // 2, 1)))
    prof = (hor > max(20, t)).sum(axis=1).astype(float)
    peaks, _ = find_peaks(prof, height=min_len * S, distance=int(2 * S))
    return peaks


def grid_places(top, valid, place_w=2.5, depth=5.0, min_inliers=3, tol=0.35):
    segs = vertical_segments(top, valid)
    lines = transverse_lines(top, valid)
    places, rows = [], []
    for yl in lines:
        for y0, y1 in [(yl - depth * S, yl), (yl, yl + depth * S)]:
            xs = np.array([s[0] for s in segs if min(s[2], y1) - max(s[1], y0) >= 0.5 * (y1 - y0)])
            if len(xs) < min_inliers:
                continue
            u = xs / (place_w * S)
            phase = (np.angle(np.mean(np.exp(2j * np.pi * u))) / (2 * np.pi)) % 1.0
            k = np.round(u - phase)
            inl = np.unique(k[np.abs(u - phase - k) * place_w < tol])
            if len(inl) < min_inliers:
                continue
            row_places = []
            for kk in range(int(inl.min()), int(inl.max())):
                xa, xb = (kk + phase) * place_w * S, (kk + 1 + phase) * place_w * S
                q = np.float32([[xa, y0], [xb, y0], [xb, y1], [xa, y1]])
                c = q.mean(axis=0).astype(int)
                if 0 <= c[1] < valid.shape[0] and 0 <= c[0] < valid.shape[1] and valid[c[1], c[0]] == 255:
                    row_places.append(q)
            places += row_places
            rows.append({"y_debut_m": round(y0 / S + Y_RANGE[0], 2), "y_fin_m": round(y1 / S + Y_RANGE[0], 2),
                         "separateurs_alignes": int(len(inl)), "places": len(row_places)})
    return places, rows, segs, lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Localisation automatique des places (vue de dessus)")
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--frame", type=int, default=None, help="image de référence (défaut : celle de la calibration)")
    args = parser.parse_args()

    calib_path = args.calibration if args.calibration.is_absolute() else ROOT / args.calibration
    calib = load_calibration(calib_path)
    H = np.array(calib["H"], float)
    video = calib_path.parent / calib["video"]
    index = args.frame if args.frame is not None else calib.get("frame", 0)
    frame = read_frame(video, index)

    top, valid, Hp = top_view(frame, H, S, X_RANGE, Y_RANGE)
    places_top, rows, segs, lines = grid_places(top, valid)
    Hinv = np.linalg.inv(Hp)
    places_img = [cv2.perspectiveTransform(q.reshape(-1, 1, 2), Hinv).reshape(-1, 2) for q in places_top]
    places_m = [(q / S + np.array([X_RANGE[0], Y_RANGE[0]])) for q in places_top]

    print(f"Séparateurs détectés : {len(segs)} ; lignes transversales : {len(lines)}")
    for r in rows:
        print(f"  rangée y = {r['y_debut_m']} .. {r['y_fin_m']} m : {r['places']} places "
              f"({r['separateurs_alignes']} séparateurs alignés sur la grille)")
    print(f"Places trouvées : {len(places_img)}")

    out = video.with_name(video.stem + "_places_auto.json")
    out.write_text(json.dumps({
        "video": video.name, "frame": index, "width": frame.shape[1], "height": frame.shape[0],
        "methode": "localisation automatique (vue de dessus, grille 2,5 m)",
        "places": [q.round(1).tolist() for q in places_img],
        "places_metres": [q.round(3).tolist() for q in places_m],
    }, indent=1), encoding="utf-8")

    vis_top = top.copy()
    for x, ya, yb in segs:
        cv2.line(vis_top, (int(x), int(ya)), (int(x), int(yb)), (255, 0, 0), 2)
    for k, q in enumerate(places_top):
        cv2.polylines(vis_top, [q.astype(np.int32)], True, (0, 0, 255), 3)
        c = q.mean(axis=0).astype(int)
        cv2.putText(vis_top, str(k + 1), tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    vis_img = frame.copy()
    for k, q in enumerate(places_img):
        cv2.polylines(vis_img, [q.astype(np.int32)], True, (0, 0, 255), 3)
        c = q.mean(axis=0).astype(int)
        cv2.putText(vis_img, str(k + 1), tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    cv2.imencode(".jpg", vis_top)[1].tofile(str(res / f"{video.stem}_localisation_dessus.jpg"))
    cv2.imencode(".jpg", vis_img)[1].tofile(str(res / f"{video.stem}_localisation_image.jpg"))
    print(f"\nPlaces enregistrées : {out.relative_to(ROOT)}")
    print(f"Images : results/{video.stem}_localisation_dessus.jpg et results/{video.stem}_localisation_image.jpg")


if __name__ == "__main__":
    main()
