"""
calibrate.py
------------
Outil de CALIBRATION de la caméra (à faire une seule fois par position de caméra).

On clique des points du sol dont la position réelle est connue grâce au marquage :
les lignes de séparation sont espacées de LARGEUR m (2,5 m) et une place mesure
LONGUEUR m (5 m).

Deux séries de clics, sur les MÊMES lignes de séparation, de GAUCHE à DROITE,
sans en sauter :
    série 1 : le BOUT AVANT de chaque ligne (côté allée, le plus proche de la caméra)
    série 2 : le point où chacune de ces lignes COUPE LA LIGNE CENTRALE
              (l'autre bout de la place, à LONGUEUR m du bout avant)

Les coordonnées en mètres sont attribuées automatiquement :
    série 1 : (0, 5), (2.5, 5), (5, 5), ...      série 2 : (0, 0), (2.5, 0), (5, 0), ...

Touches :
    clic gauche : ajouter un point        n : passer à la série 2
    z : annuler le dernier point          s : enregistrer et quitter      Échap : quitter

Ensuite : python src/homography.py <fichier de calibration>

Usage (depuis la racine du projet) :
    python src/calibrate.py database/videos/parking_soir.mp4
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LARGEUR, LONGUEUR = 2.5, 5.0
WINDOW = "Calibration : serie 1 = bouts avant des lignes, n = serie 2, s = enregistrer"
DISPLAY_WIDTH = 1280


def build_points(series1, series2):
    """Associe les clics aux coordonnées en mètres. Retourne (points_image, points_metres)."""
    img, wld = [], []
    for k, p in enumerate(series1):
        img.append(p); wld.append([k * LARGEUR, LONGUEUR])
    for k, p in enumerate(series2):
        img.append(p); wld.append([k * LARGEUR, 0.0])
    return img, wld


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration de la caméra (homographie)")
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    video = args.video if args.video.is_absolute() else ROOT / args.video
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Impossible de lire l'image {args.frame} de {video}")
    h, w = frame.shape[:2]
    scale = min(1.0, DISPLAY_WIDTH / w)
    base = cv2.resize(frame, (int(w * scale), int(h * scale)))

    series = [[], []]
    current = {"s": 0}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            series[current["s"]].append([x / scale, y / scale])

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    saved = False
    while True:
        img = base.copy()
        for s, color in ((0, (0, 0, 255)), (1, (255, 0, 0))):
            for k, (x, y) in enumerate(series[s]):
                c = (int(x * scale), int(y * scale))
                cv2.circle(img, c, 5, color, -1)
                cv2.putText(img, f"{s + 1}.{k + 1}", (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, color, 1, cv2.LINE_AA)
        msg = ("SERIE 1 (rouge) : cliquez le bout AVANT de chaque ligne, de gauche a droite - puis n"
               if current["s"] == 0 else
               "SERIE 2 (bleu) : memes lignes, point sur la LIGNE CENTRALE, de gauche a droite - puis s")
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(img, msg, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("n"):
            current["s"] = 1
        elif key == ord("z"):
            if series[current["s"]]:
                series[current["s"]].pop()
            elif current["s"] == 1:
                current["s"] = 0
        elif key == ord("s"):
            n1, n2 = len(series[0]), len(series[1])
            if n1 < 2 or n2 < 2 or n1 + n2 < 5:
                print(f"Pas assez de points (série 1 : {n1}, série 2 : {n2}). "
                      "Il faut au moins 2 points par série et 5 au total.")
                continue
            img_pts, wld_pts = build_points(series[0], series[1])
            out = video.with_name(video.stem + "_calibration.json")
            out.write_text(json.dumps({
                "video": video.name, "frame": args.frame,
                "description": f"Série 1 : bouts avant de {n1} lignes (y = {LONGUEUR} m) ; série 2 : "
                               f"croisements de {n2} lignes avec la ligne centrale (y = 0). "
                               f"Places supposées de {LARGEUR} m x {LONGUEUR} m.",
                "points_image": [[round(x, 1), round(y, 1)] for x, y in img_pts],
                "points_metres": wld_pts,
            }, indent=1), encoding="utf-8")
            print(f"{len(img_pts)} points enregistrés : {out}")
            saved = True
            break
        elif key == 27:
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    if not saved:
        print("Calibration non enregistrée.")


if __name__ == "__main__":
    main()
