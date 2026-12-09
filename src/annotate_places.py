"""
annotate_places.py
------------------
Outil d'annotation MANUELLE des places sur une image d'une vidéo.

Sert uniquement à créer la VÉRITÉ TERRAIN pour tester le système sur une
vidéo (comme les XML de PKLot). Le système final, lui, doit trouver les
places automatiquement (localisation automatique).

Utilisation de la fenêtre :
    clic gauche   : ajouter un coin (4 coins = 1 place, dans l'ordre du contour)
    z             : annuler le dernier coin (ou la dernière place)
    s ou Entrée   : enregistrer et quitter
    Échap         : quitter sans enregistrer

Résultat : un fichier JSON avec les coins de chaque place (en pixels de la vidéo d'origine).

Usage (depuis la racine du projet) :
    python src/annotate_places.py database/videos/parking_ytb.mp4
    python src/annotate_places.py database/videos/parking_ytb.mp4 --frame 1200
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WINDOW = "Annotation des places (s = enregistrer, z = annuler, Echap = quitter)"
DISPLAY_WIDTH = 1280


def read_frame(video: Path, index: int | None):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if index is None:
        index = n // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Image n° {index} illisible")
    return frame, index


def draw(base, places, current, scale):
    img = base.copy()
    for k, quad in enumerate(places):
        pts = (np.array(quad) * scale).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 255), 2)
        c = pts.mean(axis=0).astype(int)
        cv2.putText(img, str(k + 1), tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for p in current:
        cv2.circle(img, (int(p[0] * scale), int(p[1] * scale)), 4, (0, 0, 255), -1)
    if len(current) > 1:
        cv2.polylines(img, [(np.array(current) * scale).astype(np.int32)], False, (0, 0, 255), 1)
    cv2.rectangle(img, (0, 0), (430, 28), (0, 0, 0), -1)
    cv2.putText(img, f"Places : {len(places)}   coins en cours : {len(current)}/4", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotation manuelle des places (vérité terrain)")
    parser.add_argument("video", type=Path)
    parser.add_argument("--frame", type=int, default=None, help="n° de l'image (défaut : milieu)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    video = args.video if args.video.is_absolute() else ROOT / args.video
    out = args.out or video.with_name(video.stem + "_places.json")
    frame, index = read_frame(video, args.frame)
    h, w = frame.shape[:2]
    scale = min(1.0, DISPLAY_WIDTH / w)
    base = cv2.resize(frame, (int(w * scale), int(h * scale)))

    places, current = [], []
    if out.exists():                                   # reprendre une annotation existante
        places = json.loads(out.read_text(encoding="utf-8"))["places"]
        print(f"{len(places)} places déjà annotées chargées depuis {out.name}")

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x / scale, y / scale])
            if len(current) == 4:
                places.append([list(p) for p in current])
                current.clear()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    saved = False
    while True:
        cv2.imshow(WINDOW, draw(base, places, current, scale))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("z"):
            if current:
                current.pop()
            elif places:
                places.pop()
        elif key in (ord("s"), 13):
            data = {"video": video.name, "frame": index, "width": w, "height": h, "places": places}
            out.write_text(json.dumps(data, indent=1), encoding="utf-8")
            saved = True
            break
        elif key == 27:
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()
    print(f"{len(places)} places annotées." + (f" Enregistré : {out}" if saved else " (non enregistré)"))


if __name__ == "__main__":
    main()
