"""
run_video.py
------------
Applique le CNN à une vidéo de parking, place par place.

Pour une image sur STEP :
    1. découpe chaque place (même fonction crop_space que pour l'entraînement) ;
    2. le CNN donne la probabilité « occupée » de chaque place ;
    3. dessine les places (vert = libre, rouge = occupée) et le nombre de places libres.

Les places viennent d'un fichier JSON (annotate_places.py aujourd'hui ;
plus tard, la localisation automatique produira le même format).

Résultats :
    results/<video>_cnn.mp4         vidéo annotée
    results/<video>_cnn.csv         prédiction de chaque place pour chaque image traitée
    results/<video>_cnn_apercu.jpg  une image annotée (pour le rapport)
Affiche aussi la cadence (images/s) du traitement.

Lissage temporel (--smooth) : l'état affiché d'une place est le vote majoritaire
des SMOOTH dernières prédictions, pour éviter qu'une place « clignote ».

Usage (depuis la racine du projet) :
    python src/run_video.py database/videos/parking_ytb.mp4
    python src/run_video.py database/videos/parking_ytb.mp4 --step 30 --smooth 5
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from model import ParkingCNN, to_tensor
from prepare_dataset import crop_space

ROOT = Path(__file__).resolve().parent.parent
GREEN, RED = (0, 200, 0), (0, 0, 255)


def load_model(path: Path) -> ParkingCNN:
    ckpt = torch.load(path, map_location="cpu")
    model = ParkingCNN()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def predict(model, frame, places) -> np.ndarray:
    batch = torch.stack([to_tensor(crop_space(frame, q)) for q in places])
    with torch.no_grad():
        return torch.softmax(model(batch), dim=1)[:, 1].numpy()


def draw(frame, places, probs, info: str):
    out = frame.copy()
    for k, (q, p) in enumerate(zip(places, probs)):
        color = RED if p >= 0.5 else GREEN
        cv2.polylines(out, [q.astype(np.int32)], True, color, 3)
        c = q.mean(axis=0).astype(int)
        cv2.putText(out, str(k + 1), (c[0] - 10, c[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (620, 50), (0, 0, 0), -1)
    cv2.putText(out, info, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="CNN libre / occupée sur une vidéo")
    parser.add_argument("video", type=Path)
    parser.add_argument("--places", type=Path, default=None, help="JSON des places (défaut : <video>_places.json)")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "cnn_best.pt")
    parser.add_argument("--step", type=int, default=15, help="traiter une image sur STEP")
    parser.add_argument("--smooth", type=int, default=7,
                        help="lissage temporel : vote majoritaire sur les N dernières images traitées (1 = aucun)")
    args = parser.parse_args()

    video = args.video if args.video.is_absolute() else ROOT / args.video
    places_file = args.places or video.with_name(video.stem + "_places.json")
    data = json.loads(places_file.read_text(encoding="utf-8"))
    places = [np.array(q, np.float32) for q in data["places"]]
    print(f"{len(places)} places chargées depuis {places_file.name}")

    model = load_model(args.model)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_cnn.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / args.step), (w, h))

    rows, times, idx = [], [], 0
    history = []                                   # dernières prédictions brutes (lissage temporel)
    preview_at = (n // 2) // args.step * args.step
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.step == 0:
            t0 = time.perf_counter()
            probs = predict(model, frame, places)
            raw = (probs >= 0.5).astype(int)
            history = (history + [raw])[-args.smooth:]
            smooth = (np.mean(history, axis=0) >= 0.5).astype(int)   # vote majoritaire
            times.append(time.perf_counter() - t0)
            n_free = int((smooth == 0).sum())
            info = f"t = {idx / fps:5.1f} s   libres : {n_free} / {len(places)}"
            annotated = draw(frame, places, smooth.astype(float), info)
            writer.write(annotated)
            if idx == preview_at:
                cv2.imencode(".jpg", annotated)[1].tofile(str(out_dir / f"{video.stem}_cnn_apercu.jpg"))
            for k, p in enumerate(probs):
                rows.append({"frame": idx, "time_s": round(idx / fps, 2), "place": k + 1,
                             "prob_occupee": round(float(p), 4), "pred": int(raw[k]),
                             "pred_lisse": int(smooth[k])})
            if len(times) % 20 == 0:
                print(f"  {idx}/{n} images...")
        idx += 1
    cap.release()
    writer.release()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{video.stem}_cnn.csv", index=False)
    mean_t = float(np.mean(times))
    occ = df.groupby("frame")["pred_lisse"].mean()
    piv_raw = df.pivot(index="frame", columns="place", values="pred")
    piv_s = df.pivot(index="frame", columns="place", values="pred_lisse")
    ch_raw = int((piv_raw.diff().abs() > 0).sum().sum())
    ch_s = int((piv_s.diff().abs() > 0).sum().sum())
    print(f"\nImages traitées : {len(times)} (une sur {args.step})")
    print(f"Temps moyen par image (découpage + CNN, {len(places)} places) : {mean_t * 1000:.0f} ms"
          f"  ->  {1 / mean_t:.1f} images/s")
    print(f"Taux d'occupation : min {occ.min():.0%}, max {occ.max():.0%}, moyenne {occ.mean():.0%}")
    print(f"Changements d'état (toutes places) : {ch_raw} sans lissage -> {ch_s} avec lissage ({args.smooth} images)")
    print(f"\nRésultats dans results/ : {video.stem}_cnn.mp4, {video.stem}_cnn.csv, {video.stem}_cnn_apercu.jpg")


if __name__ == "__main__":
    main()
