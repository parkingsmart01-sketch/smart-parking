"""
app.py
------
Application web (Flask) de démonstration du système de parking intelligent.

Fonctions :
    - plan du parking vu de dessus, mis à jour en temps réel (état de chaque place) ;
    - vue caméra annotée correspondante ;
    - réservation d'une place libre (clic sur le plan), annulation ;
    - statistiques d'occupation par heure (historique PKLot) ;
    - prévision du taux d'occupation à 15, 30 et 60 min (méthode « profil corrigé »).

« Temps réel » : l'application REJOUE en boucle les résultats produits par run_video.py
(results/<video>_cnn.csv et results/<video>_cnn.mp4), comme si la caméra filmait en direct.
Elle enregistre aussi son propre historique d'occupation (results/historique_app.csv).

Lancement (depuis la racine du projet) :
    python app.py                                   # vidéo parking_reel (3 voitures)
    python app.py --video parking_1voiture          # autre vidéo traitée par run_video.py
    python app.py --video parking_vide --heure 07:30   # + heure simulée pour la prévision
puis ouvrir http://127.0.0.1:5000 dans le navigateur.
"""

import csv
import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

import argparse

ROOT = Path(__file__).resolve().parent
_parser = argparse.ArgumentParser(description="Application web Smart Parking")
_parser.add_argument("--video", default="parking_reel",
                     help="nom de la vidéo traitée par run_video.py (parking_reel, parking_1voiture, parking_vide)")
_parser.add_argument("--heure", default=None, help='heure simulée pour la prévision, ex. "09:30"')
ARGS, _ = _parser.parse_known_args()

VIDEO = ARGS.video


def find_places(video):
    """Fichier des places : plan reporté depuis une autre vidéo s'il existe (marquage illisible),
    sinon localisation automatique."""
    for folder in (ROOT / "database" / "videos", ROOT / "config"):
        for suffix in ("_places_plan.json", "_places_auto.json"):
            p = folder / f"{video}{suffix}"
            if p.exists():
                return p
    raise FileNotFoundError(f"Aucun fichier de places pour {video} (database/videos ou config)")


PLACES_JSON = find_places(VIDEO)
STATES_CSV = ROOT / "results" / f"{VIDEO}_cnn.csv"
CAMERA_MP4 = ROOT / "results" / f"{VIDEO}_cnn.mp4"
FORECAST_JSON = ROOT / "models" / "prevision.json"
RESERVATIONS_JSON = ROOT / "results" / f"reservations_{VIDEO}.json"   # une liste par vidéo (numéros différents)
HISTORY_CSV = ROOT / "results" / "historique_app.csv"
SITE_HISTORIQUE = "PUCPR"            # site PKLot utilisé comme historique
RESERVATION_MIN = 15                 # durée d'une réservation
DEMO_HEURE = ARGS.heure              # ex. "09:30" : heure simulée pour la démonstration (None = heure réelle)
STATE_NAMES = {0: "libre", 1: "occupée", 2: "mal garée", 3: "réservée"}

app = Flask(__name__)
lock = threading.Lock()

# ----------------------------------------------------------------------------- données
places = json.loads(PLACES_JSON.read_text(encoding="utf-8"))
PLACES_M = places["places_metres"]
if not STATES_CSV.exists():
    raise FileNotFoundError(f"{STATES_CSV.name} introuvable : lancer d'abord src/run_video.py sur {VIDEO}")

states_df = pd.read_csv(STATES_CSV)
STATE_COL = "etat_lisse" if "etat_lisse" in states_df.columns else "pred"
TIMES = np.array(sorted(states_df["time_s"].unique()))
STATES_BY_TIME = {t: g.sort_values("place")[STATE_COL].astype(int).tolist()
                  for t, g in states_df.groupby("time_s")}
DURATION = float(TIMES[-1]) + (TIMES[1] - TIMES[0] if len(TIMES) > 1 else 1.0)
START = time.time()

forecast = json.loads(FORECAST_JSON.read_text(encoding="utf-8"))

reservations = {}                     # n° de place (str) -> {"nom": ..., "fin": iso}
if RESERVATIONS_JSON.exists():
    reservations = json.loads(RESERVATIONS_JSON.read_text(encoding="utf-8"))

camera = cv2.VideoCapture(str(CAMERA_MP4)) if CAMERA_MP4.exists() else None
last_history = {"minute": None}


def video_time() -> float:
    """Instant de la vidéo rejouée en boucle."""
    return (time.time() - START) % DURATION


def current_detection():
    t = video_time()
    k = int(np.searchsorted(TIMES, t, side="right")) - 1
    return float(TIMES[max(k, 0)]), STATES_BY_TIME[TIMES[max(k, 0)]]


def save_reservations():
    RESERVATIONS_JSON.write_text(json.dumps(reservations, indent=1, ensure_ascii=False), encoding="utf-8")


def update_reservations(detected):
    """Supprime les réservations expirées ou honorées (la voiture est arrivée)."""
    now = datetime.now()
    changed = False   # (les réservations suivent l'heure réelle)
    for pid in list(reservations):
        k = int(pid) - 1
        if datetime.fromisoformat(reservations[pid]["fin"]) < now or detected[k] != 0:
            del reservations[pid]
            changed = True
    if changed:
        save_reservations()


def profile_value(minutes):
    """Taux habituel (profil de semaine du site historique) à une heure donnée (minutes)."""
    key = f"{SITE_HISTORIQUE}|semaine"
    prof = {int(k): v for k, v in forecast["profils"].get(key, {}).items()}
    if not prof:
        return None
    slots = np.array(sorted(prof))
    vals = np.array([prof[s] for s in slots])
    return float(np.interp(minutes, slots, vals))     # constant avant 6 h et après 18 h


def clock() -> datetime:
    """Heure utilisée pour la prévision (réelle, ou simulée avec --heure pour une démonstration)."""
    now = datetime.now()
    if DEMO_HEURE:
        hh, mm = map(int, DEMO_HEURE.split(":"))
        start = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return start + (now - datetime.fromtimestamp(START))
    return now


def predict(taux_now):
    """Méthode « profil corrigé » : taux actuel + variation habituelle à cette heure."""
    now = clock()
    m = now.hour * 60 + now.minute
    p_now = profile_value(m)
    out = {}
    for h in (15, 30, 60):
        if p_now is None:
            out[h] = taux_now
        else:
            out[h] = float(np.clip(taux_now + profile_value(m + h) - p_now, 0, 1))
    return out


def record_history(taux):
    """Historique enregistré par l'application (une ligne par minute)."""
    minute = clock().strftime("%Y-%m-%d %H:%M")
    if last_history["minute"] == minute:
        return
    last_history["minute"] = minute
    new = not HISTORY_CSV.exists()
    with open(HISTORY_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date_heure", "taux_indisponible"])
        w.writerow([minute, round(taux, 4)])


# ----------------------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("index.html", n_places=len(PLACES_M), duree=RESERVATION_MIN)


@app.route("/api/places")
def api_places():
    return jsonify({"places": PLACES_M})


@app.route("/api/etat")
def api_etat():
    t, detected = current_detection()
    with lock:
        update_reservations(detected)
        states = [3 if str(k + 1) in reservations else s for k, s in enumerate(detected)]
        res = {pid: r.get("fin_affichee", r["fin"][11:16]) for pid, r in reservations.items()}
    n = len(states)
    taux = sum(1 for s in states if s in (1, 2)) / n          # places réellement prises
    record_history(taux)
    prev = predict(taux)
    return jsonify({
        "t_video": round(t, 1),
        "etats": states,
        "noms": [STATE_NAMES[s] for s in states],
        "reservations": res,
        "libres": states.count(0), "occupees": states.count(1), "mal_garees": states.count(2),
        "reservees": states.count(3), "total": n,
        "taux": round(taux * 100, 1),
        "prevision": {str(h): round(v * 100, 1) for h, v in prev.items()},
        "heure": clock().strftime("%H:%M") + (" (simulée)" if DEMO_HEURE else ""),
    })


@app.route("/api/reserver", methods=["POST"])
def api_reserver():
    data = request.get_json(force=True)
    pid = str(int(data.get("place", 0)))
    nom = (data.get("nom") or "").strip()[:40] or "client"
    if not 1 <= int(pid) <= len(PLACES_M):
        return jsonify({"ok": False, "message": "Place inconnue."}), 400
    _, detected = current_detection()
    with lock:
        update_reservations(detected)
        if pid in reservations:
            return jsonify({"ok": False, "message": f"La place {pid} est déjà réservée."}), 409
        if detected[int(pid) - 1] != 0:
            etat = STATE_NAMES[detected[int(pid) - 1]]
            return jsonify({"ok": False, "message": f"La place {pid} n'est pas libre ({etat})."}), 409
        fin = datetime.now() + timedelta(minutes=RESERVATION_MIN)                 # expiration réelle
        fin_aff = (clock() + timedelta(minutes=RESERVATION_MIN)).strftime("%H:%M")  # heure affichée
        reservations[pid] = {"nom": nom, "fin": fin.isoformat(timespec="seconds"), "fin_affichee": fin_aff}
        save_reservations()
    return jsonify({"ok": True, "message": f"Place {pid} réservée pour {nom} jusqu'à {fin_aff}."})


@app.route("/api/annuler", methods=["POST"])
def api_annuler():
    pid = str(int(request.get_json(force=True).get("place", 0)))
    with lock:
        if pid not in reservations:
            return jsonify({"ok": False, "message": f"Aucune réservation sur la place {pid}."}), 404
        del reservations[pid]
        save_reservations()
    return jsonify({"ok": True, "message": f"Réservation de la place {pid} annulée."})


@app.route("/api/stats")
def api_stats():
    hourly = forecast["occupation_par_heure"].get(SITE_HISTORIQUE, {})
    return jsonify({"site": SITE_HISTORIQUE,
                    "par_heure": {int(h): v for h, v in hourly.items() if v == v}})


@app.route("/api/camera.jpg")
def api_camera():
    if camera is None:
        return Response(status=404)
    with lock:
        camera.set(cv2.CAP_PROP_POS_MSEC, video_time() * 1000)
        ok, frame = camera.read()
    if not ok:
        return Response(status=404)
    frame = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
    return Response(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(),
                    mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    n_csv = states_df["place"].nunique()
    if n_csv != len(PLACES_M):
        print(f"ATTENTION : {len(PLACES_M)} places dans {PLACES_JSON.name} mais {n_csv} dans {STATES_CSV.name}")
    print(f"Vidéo : {VIDEO}  ({len(PLACES_M)} places, fichier {PLACES_JSON.name})")
    print("Application : http://127.0.0.1:5000  (Ctrl + C pour arrêter)")
    app.run(debug=False, threaded=True)
