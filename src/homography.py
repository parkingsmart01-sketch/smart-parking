"""
homography.py
-------------
Homographie entre l'image de la caméra et le plan du parking vu de dessus (en mètres).

Le sol du parking est plan : une matrice H (3 x 3) suffit pour passer d'un point
de l'image (pixels) à un point du plan (mètres). H est estimée UNE FOIS par caméra
(calibration) à partir de points du sol dont on connaît la position réelle :
au moins 4, idéalement plus (moindres carrés, plus robuste).

Fichier de calibration (JSON) :
    {
      "video": "parking_reel.mp4",
      "frame": 0,
      "points_image":  [[x, y], ...],      # pixels dans l'image
      "points_metres": [[X, Y], ...]       # mètres sur le plan (même ordre)
    }

Ce script :
    1. calcule H (cv2.findHomography) et l'ajoute au fichier JSON ;
    2. mesure l'erreur : erreur moyenne sur les points de calibration, et erreur
       « en validation croisée » (chaque point est prédit par une H calculée sans lui) ;
    3. enregistre la vue de dessus avec une grille de 2,5 m (results/<video>_vue_dessus.jpg).

Usage (depuis la racine du projet) :
    python src/homography.py database/videos/parking_reel_calibration.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- outils
def compute_h(img_pts, world_pts) -> np.ndarray:
    """H : pixels -> mètres (moindres carrés sur tous les points)."""
    H, _ = cv2.findHomography(np.float32(img_pts), np.float32(world_pts), 0)
    return H


def project(H, pts) -> np.ndarray:
    pts = np.float32(pts).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def top_view(img, H, S=50, x_range=(-6, 20), y_range=(-6, 14)):
    """Image redressée vue de dessus : S pixels par mètre, zone x_range × y_range (m).
    Retourne l'image, le masque des pixels vus par la caméra et la matrice pixels -> vue de dessus."""
    T = np.array([[S, 0, -x_range[0] * S], [0, S, -y_range[0] * S], [0, 0, 1]], float)
    Hp = T @ H
    size = (int((x_range[1] - x_range[0]) * S), int((y_range[1] - y_range[0]) * S))
    top = cv2.warpPerspective(img, Hp, size)
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), Hp, size)
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    return top, valid, Hp


def read_frame(video: Path, index: int = 0):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Impossible de lire l'image {index} de {video}")
    return frame


def load_calibration(path: Path) -> dict:
    calib = json.loads(path.read_text(encoding="utf-8"))
    if "H" not in calib:
        calib["H"] = compute_h(calib["points_image"], calib["points_metres"]).tolist()
    return calib


# --------------------------------------------------------------------------- script
def main() -> None:
    parser = argparse.ArgumentParser(description="Calcul et vérification de l'homographie")
    parser.add_argument("calibration", type=Path)
    args = parser.parse_args()

    calib_path = args.calibration if args.calibration.is_absolute() else ROOT / args.calibration
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    img_pts = np.float32(calib["points_image"])
    wld_pts = np.float32(calib["points_metres"])
    n = len(img_pts)
    if n < 4:
        raise ValueError("Il faut au moins 4 points.")

    H = compute_h(img_pts, wld_pts)
    err = np.linalg.norm(project(H, img_pts) - wld_pts, axis=1)

    loo = []
    if n >= 5:
        for i in range(n):
            keep = np.arange(n) != i
            Hi = compute_h(img_pts[keep], wld_pts[keep])
            loo.append(np.linalg.norm(project(Hi, img_pts[i:i + 1])[0] - wld_pts[i]))

    print(f"Points de calibration : {n}")
    print("Matrice H (pixels -> mètres) :")
    print(np.array2string(H, precision=5, suppress_small=True))
    print(f"\nErreur sur les points de calibration : moyenne {err.mean():.2f} m, max {err.max():.2f} m")
    if loo:
        print(f"Erreur en validation croisée (point exclu) : moyenne {np.mean(loo):.2f} m, "
              f"max {np.max(loo):.2f} m")

    calib["H"] = H.tolist()
    calib["erreur_moyenne_m"] = round(float(err.mean()), 3)
    if loo:
        calib["erreur_validation_croisee_m"] = round(float(np.mean(loo)), 3)
    calib_path.write_text(json.dumps(calib, indent=1), encoding="utf-8")

    # Vue de dessus avec grille de 2,5 m et points de calibration
    video = calib_path.parent / calib["video"]
    frame = read_frame(video, calib.get("frame", 0))
    S, xr, yr = 50, (-6, 20), (-6, 14)
    top, valid, Hp = top_view(frame, H, S, xr, yr)
    for xm in np.arange(xr[0], xr[1] + 0.01, 2.5):
        x = int((xm - xr[0]) * S)
        cv2.line(top, (x, 0), (x, top.shape[0]), (0, 0, 255), 1)
    for ym in np.arange(yr[0], yr[1] + 0.01, 5.0):
        y = int((ym - yr[0]) * S)
        cv2.line(top, (0, y), (top.shape[1], y), (255, 0, 0), 1)
    for X, Y in wld_pts:
        cv2.circle(top, (int((X - xr[0]) * S), int((Y - yr[0]) * S)), 8, (0, 200, 0), -1)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{Path(calib['video']).stem}_vue_dessus.jpg"
    cv2.imencode(".jpg", top)[1].tofile(str(out))

    vis = frame.copy()
    for (x, y), (X, Y) in zip(img_pts, wld_pts):
        cv2.circle(vis, (int(x), int(y)), 8, (0, 200, 0), -1)
        cv2.putText(vis, f"({X:g};{Y:g})", (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
    out2 = out_dir / f"{Path(calib['video']).stem}_points_calibration.jpg"
    cv2.imencode(".jpg", vis)[1].tofile(str(out2))
    print(f"\nH enregistrée dans {calib_path.name}")
    print(f"Images : {out.relative_to(ROOT)} et {out2.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
