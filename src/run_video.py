"""
run_video.py
------------
Applique le système à une vidéo de parking, place par place.

Pour une image sur STEP :
    1. compensation des petits mouvements de la caméra (corrélation de phase avec
       l'image de référence sur laquelle les places ont été définies) ;
    2. découpage de chaque place (même fonction crop_space que pour l'entraînement),
       zone agrandie vers le haut (--extend) car la caméra est basse ;
    3. le CNN donne la probabilité « occupée » de chaque place ;
    4. (extension) détection des VÉHICULES MAL GARÉS : si une calibration est fournie,
       une fenêtre de la taille d'une place glisse le long de chaque rangée (pas de 0,5 m,
       en mètres sur le plan, reprojetée dans l'image). Le CNN donne un profil d'occupation ;
       chaque véhicule est un intervalle de ce profil. Si le centre du véhicule tombe près
       d'une ligne de séparation (et non au centre d'une place), il est à cheval : les deux
       places voisines deviennent indisponibles (orange). Un décalage systématique dû à la
       perspective est estimé (médiane sur tous les véhicules vus) et retiré ;
    5. lissage temporel (vote majoritaire sur les SMOOTH dernières images traitées) ;
    6. dessin : vert = libre, rouge = occupée, orange = véhicule mal garé ;
    7. si les places sont connues en mètres (localize_places.py) : PLAN 2D vu de dessus mis
       à jour à chaque image, et vidéo de démonstration caméra + plan.

Les places viennent d'un fichier JSON : annotate_places.py (à la main) ou
localize_places.py (automatique, avec les coordonnées en mètres).

Résultats :
    results/<video>_cnn.mp4         vidéo annotée
    results/<video>_cnn.csv         état de chaque place pour chaque image traitée
    results/<video>_cnn_apercu.jpg  une image annotée (pour le rapport)
    results/<video>_demo.mp4        caméra + plan 2D côte à côte (démonstration)

Usage (depuis la racine du projet) :
    python src/run_video.py database/videos/parking_reel.mp4 --places database/videos/parking_reel_places_auto.json --calib database/videos/parking_reel_calibration.json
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
from plan2d import draw_plan, side_by_side
from prepare_dataset import crop_space

ROOT = Path(__file__).resolve().parent.parent
GREEN, RED, ORANGE = (0, 200, 0), (0, 0, 255), (0, 140, 255)


def load_model(path: Path) -> ParkingCNN:
    ckpt = torch.load(path, map_location="cpu")
    model = ParkingCNN()
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def predict(model, frame, quads) -> np.ndarray:
    batch = torch.stack([to_tensor(crop_space(frame, q)) for q in quads])
    with torch.no_grad():
        return torch.softmax(model(batch), dim=1)[:, 1].numpy()


def small_gray(frame, width):
    h = int(frame.shape[0] * width / frame.shape[1])
    return np.float32(cv2.cvtColor(cv2.resize(frame, (width, h)), cv2.COLOR_BGR2GRAY))


def extend_up(q, alpha):
    """Agrandit le quadrilatère vers le haut de l'image : avec une caméra basse, la caisse du
    véhicule apparaît au-dessus de sa place au sol."""
    if alpha <= 0:
        return q
    q = np.float32(q).copy()
    order = np.argsort(q[:, 1])
    top, bottom = order[:2], order[2:]
    q[top, 1] -= alpha * (q[bottom, 1].mean() - q[top, 1].mean())
    return q


def rows_from_places(places_m, tol=0.3):
    """Regroupe les places (en mètres) par rangée : (y0, y1, x_min, x_max, largeur, [indices])."""
    rows = []
    for k, q in enumerate(places_m):
        x0, y0 = np.min(q, axis=0)
        x1, y1 = np.max(q, axis=0)
        for r in rows:
            if abs(r["y0"] - y0) < tol and abs(r["y1"] - y1) < tol:
                r["idx"].append(k); r["x0"] = min(r["x0"], x0); r["x1"] = max(r["x1"], x1)
                break
        else:
            rows.append({"y0": y0, "y1": y1, "x0": x0, "x1": x1, "w": x1 - x0, "idx": [k]})
    for r in rows:
        r["idx"].sort(key=lambda k: np.min(places_m[k][:, 0]))
        r["w"] = (r["x1"] - r["x0"]) / len(r["idx"])
    return rows


def scan_windows(row, H_inv, step=0.5):
    """Fenêtres de la taille d'une place qui glissent le long de la rangée (en mètres -> image)."""
    w = row["w"]
    centres = np.arange(row["x0"], row["x1"] + 1e-6, step)
    quads = []
    for c in centres:
        m = np.float32([[c - w / 2, row["y0"]], [c + w / 2, row["y0"]], [c + w / 2, row["y1"]], [c - w / 2, row["y1"]]])
        quads.append(cv2.perspectiveTransform(m.reshape(-1, 1, 2), H_inv).reshape(-1, 2).astype(np.float32))
    return centres, quads


def vehicle_extents(centres, p, thr=0.5, min_len=1.0):
    """Intervalles (en mètres) où la fenêtre glissante voit un véhicule (bords à mi-hauteur)."""
    occ = p >= thr
    runs, k = [], 0
    while k < len(occ):
        if not occ[k]:
            k += 1
            continue
        j = k
        while j + 1 < len(occ) and occ[j + 1]:
            j += 1
        def edge(a, b):
            if b < 0 or b >= len(p):
                return centres[a]
            return centres[b] + (centres[a] - centres[b]) * (thr - p[b]) / max(p[a] - p[b], 1e-6)
        L, R = edge(k, k - 1), edge(j, j + 1)
        if R - L >= min_len:
            runs.append((L, R))
        k = j + 1
    return runs


def draw(frame, places, state, info: str):
    out = frame.copy()
    for k, (q, s) in enumerate(zip(places, state)):
        color = {0: GREEN, 1: RED, 2: ORANGE}[int(s)]
        cv2.polylines(out, [q.astype(np.int32)], True, color, 3)
        c = q.mean(axis=0).astype(int)
        cv2.putText(out, str(k + 1), (c[0] - 10, c[1] + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        if s == 2:
            cv2.putText(out, "MAL GARE", (c[0] - 45, c[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        ORANGE, 2, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (760, 50), (0, 0, 0), -1)
    cv2.putText(out, info, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Système complet sur une vidéo")
    parser.add_argument("video", type=Path)
    parser.add_argument("--places", type=Path, default=None, help="JSON des places (défaut : <video>_places.json)")
    parser.add_argument("--calib", type=Path, default=None, help="calibration (homographie) : active la détection des véhicules mal garés")
    parser.add_argument("--extend", type=float, default=0.5,
                        help="agrandissement des zones vers le haut (fraction de leur hauteur) ; 0 pour une caméra haute")
    parser.add_argument("--seuil-mal-gare", type=float, default=0.3,
                        help="décalage du centre du véhicule (fraction de largeur de place) au-delà duquel il est à cheval")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "cnn_best.pt")
    parser.add_argument("--step", type=int, default=15, help="traiter une image sur STEP")
    parser.add_argument("--smooth", type=int, default=7, help="lissage temporel : vote sur N images (1 = aucun)")
    parser.add_argument("--no-stab", action="store_true", help="désactive la compensation des mouvements de la caméra")
    args = parser.parse_args()

    resolve = lambda p: p if p.is_absolute() else ROOT / p
    video = resolve(args.video)
    places_file = resolve(args.places) if args.places else video.with_name(video.stem + "_places.json")
    data = json.loads(places_file.read_text(encoding="utf-8"))
    places = [np.array(q, np.float32) for q in data["places"]]
    print(f"{len(places)} places chargées depuis {places_file.name}")

    rows_m, scans, offsets = [], [], {}
    if args.calib and "places_metres" in data:
        calib = json.loads(resolve(args.calib).read_text(encoding="utf-8"))
        H_inv = np.linalg.inv(np.array(calib["H"], float))
        rows_m = rows_from_places([np.array(q, np.float32) for q in data["places_metres"]])
        scans = [scan_windows(r, H_inv) for r in rows_m]
        print(f"Détection des véhicules mal garés : {len(rows_m)} rangées balayées "
              f"({sum(len(c) for c, _ in scans)} fenêtres par image)")

    model = load_model(resolve(args.model))

    ref_cap = cv2.VideoCapture(str(video))
    ref_cap.set(cv2.CAP_PROP_POS_FRAMES, data.get("frame", 0))
    ok, ref_frame = ref_cap.read()
    ref_cap.release()
    small_w = 640
    ref_small = small_gray(ref_frame, small_w) if ok else None

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_cnn.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, fps / args.step), (w, h))

    places_m = data.get("places_metres")
    demo_writer = None                       # vidéo de démonstration : caméra + plan 2D
    rows, times, shifts, history, idx = [], [], [], [], 0
    preview_at = (n // 2) // args.step * args.step
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.step == 0:
            t0 = time.perf_counter()
            if ref_small is not None and not args.no_stab:
                (dx, dy), _ = cv2.phaseCorrelate(ref_small, small_gray(frame, small_w))
                shift = np.float32([dx, dy]) * frame.shape[1] / small_w
            else:
                shift = np.float32([0, 0])
            shifts.append(shift)
            cur_places = [q + shift for q in places]
            scan_quads = [extend_up(q + shift, args.extend) for _, quads in scans for q in quads]
            probs_all = predict(model, frame, [extend_up(q, args.extend) for q in cur_places] + scan_quads)
            probs, p_scan = probs_all[:len(places)], probs_all[len(places):]

            # 0 = libre, 1 = occupée, 2 = véhicule à cheval (mal garé)
            raw = (probs >= 0.5).astype(int)
            pos = 0
            for ri, (row, (centres, quads)) in enumerate(zip(rows_m, scans)):
                p_row = p_scan[pos:pos + len(quads)]
                row_off = offsets.setdefault(ri, [])
                pos += len(quads)
                for L, R in vehicle_extents(centres, p_row):
                    # position du centre du véhicule dans sa place : -0.5..0.5 (0 = centré)
                    u = ((L + R) / 2 - row["x0"]) / row["w"]
                    row_off.append(u - np.floor(u) - 0.5)
                    # décalage systématique dû à la perspective : médiane sur les véhicules vus
                    # dans cette rangée (au moins 3 observations)
                    lean = float(np.median(row_off)) if len(row_off) >= 3 else 0.0
                    r = u - lean
                    frac = r - np.floor(r) - 0.5
                    if abs(frac) > args.seuil_mal_gare:              # centre près d'une ligne
                        k_line = int(np.round(r))                    # n° de la ligne dans la rangée
                        if 1 <= k_line <= len(row["idx"]) - 1:
                            raw[row["idx"][k_line - 1]] = raw[row["idx"][k_line]] = 2
            history = (history + [raw])[-args.smooth:]
            hist = np.array(history)
            smooth = np.array([np.bincount(hist[:, k], minlength=3).argmax() for k in range(len(places))])
            times.append(time.perf_counter() - t0)

            n_free = int((smooth == 0).sum())
            n_bad = int((smooth == 2).sum())
            info = f"t = {idx / fps:5.1f} s   libres : {n_free} / {len(places)}"
            if n_bad:
                info += "   mal gare !"
            annotated = draw(frame, cur_places, smooth, info)
            writer.write(annotated)
            if places_m is not None:
                demo = side_by_side(annotated, draw_plan(places_m, smooth))
                if demo_writer is None:
                    demo_writer = cv2.VideoWriter(str(out_dir / f"{video.stem}_demo.mp4"),
                                                  cv2.VideoWriter_fourcc(*"mp4v"),
                                                  max(1.0, fps / args.step), (demo.shape[1], demo.shape[0]))
                demo_writer.write(demo)
            if idx == preview_at:
                cv2.imencode(".jpg", annotated)[1].tofile(str(out_dir / f"{video.stem}_cnn_apercu.jpg"))
                if places_m is not None:
                    cv2.imencode(".jpg", demo)[1].tofile(str(out_dir / f"{video.stem}_demo_apercu.jpg"))
            for k, p in enumerate(probs):
                rows.append({"frame": idx, "time_s": round(idx / fps, 2), "place": k + 1,
                             "prob_occupee": round(float(p), 4), "etat_brut": int(raw[k]),
                             "etat_lisse": int(smooth[k])})
            if len(times) % 20 == 0:
                print(f"  {idx}/{n} images...")
        idx += 1
    cap.release()
    writer.release()
    if demo_writer is not None:
        demo_writer.release()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / f"{video.stem}_cnn.csv", index=False)
    mean_t = float(np.mean(times))
    unavailable = df.assign(indispo=df["etat_lisse"] > 0).groupby("frame")["indispo"].mean()
    piv_raw = df.pivot(index="frame", columns="place", values="etat_brut")
    piv_s = df.pivot(index="frame", columns="place", values="etat_lisse")
    sh = np.abs(np.array(shifts))
    print(f"\nImages traitées : {len(times)} (une sur {args.step})")
    print(f"Temps moyen par image ({len(places)} places + {len(scan_quads) if scans else 0} fenêtres glissantes) : "
          f"{mean_t * 1000:.0f} ms  ->  {1 / mean_t:.1f} images/s")
    print(f"Places indisponibles : min {unavailable.min():.0%}, max {unavailable.max():.0%}, "
          f"moyenne {unavailable.mean():.0%}")
    print(f"Mouvement de la caméra compensé : max {sh.max(axis=0)[0]:.0f} px (x), {sh.max(axis=0)[1]:.0f} px (y)")
    print(f"Changements d'état : {int((piv_raw.diff().abs() > 0).sum().sum())} sans lissage -> "
          f"{int((piv_s.diff().abs() > 0).sum().sum())} avec lissage ({args.smooth} images)")
    for ri, off in offsets.items():
        if off:
            print(f"Rangée {ri + 1} : décalage systématique des véhicules {np.median(off):+.2f} largeur de place "
                  f"({len(off)} observations)")
    if rows_m:
        bad = (piv_s == 2).mean()
        for place, ratio in bad[bad > 0].items():
            print(f"  place {place} : véhicule mal garé sur {ratio:.0%} des images")
    print(f"\nRésultats dans results/ : {video.stem}_cnn.mp4, {video.stem}_cnn.csv, {video.stem}_cnn_apercu.jpg")
    if places_m is not None:
        print(f"Démonstration caméra + plan 2D : {video.stem}_demo.mp4, {video.stem}_demo_apercu.jpg")


if __name__ == "__main__":
    main()
