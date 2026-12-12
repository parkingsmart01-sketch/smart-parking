"""
forecast.py
-----------
Extension obligatoire : PRÉVISION À COURT TERME du taux d'occupation, à partir de
l'historique enregistré. Produit aussi les STATISTIQUES D'OCCUPATION PAR HEURE.

Historique utilisé : PKLot (results/pklot_index.csv). Pour chaque image on connaît
l'heure (nom du fichier) et le nombre de places libres / occupées : on obtient une
série « taux d'occupation » toutes les ~5 minutes, de 6 h à 18 h, sur ~100 journées.

Méthodes comparées (prévision à l'horizon h = 15, 30 et 60 min) :
    persistance     : le taux reste le même (référence)
    tendance        : on prolonge la variation des 30 dernières minutes
    profil horaire  : moyenne, sur les jours d'apprentissage du même type (semaine ou
                      week-end), du taux à l'heure visée
    profil corrigé  : taux actuel + variation habituelle (profil) entre maintenant et l'heure visée
    régression      : régression linéaire sur (taux actuel, variations récentes, profil, heure)

Évaluation : erreur absolue moyenne (MAE, en points de %) sur des JOURNÉES non
utilisées pour l'apprentissage (séparation par date, 70 % / 30 % des jours par site).

Résultats :
    results/prevision_resultats.csv     MAE par méthode, horizon et site
    results/prevision_exemple.png       une journée de test : réel vs prévisions (30 min)
    results/occupation_par_heure.csv    taux moyen par heure et par site (statistiques)
    results/occupation_par_heure.png
    models/prevision.json               profils horaires + coefficients (utilisés par Flask)

Usage (depuis la racine du projet) :
    python src/forecast.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INDEX_CSV = ROOT / "results" / "pklot_index.csv"
STEP_MIN = 5                           # grille régulière de 5 minutes
DAY_START, DAY_END = 6 * 60, 18 * 60   # minutes depuis minuit
HORIZONS = [15, 30, 60]
SEED = 42


# --------------------------------------------------------------------------- données
def load_series() -> pd.DataFrame:
    """Une ligne par (site, jour, créneau de 5 min) avec le taux d'occupation."""
    df = pd.read_csv(INDEX_CSV)
    df = df[(df["xml_ok"] == 1) & (df["n_free"] + df["n_occupied"] > 0)].copy()
    df["ts"] = pd.to_datetime(df["image"].str.extract(r"(\d{4}-\d{2}-\d{2}_\d{2}_\d{2}_\d{2})")[0],
                              format="%Y-%m-%d_%H_%M_%S")
    df["taux"] = df["n_occupied"] / (df["n_free"] + df["n_occupied"])
    df["jour"] = df["ts"].dt.date.astype(str)               # date réelle (nom du fichier)
    df["minute"] = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df["slot"] = (df["minute"] // STEP_MIN) * STEP_MIN

    rows = []
    grid = np.arange(DAY_START, DAY_END + 1, STEP_MIN)
    for (site, jour), g in df.groupby(["site", "jour"]):
        s = g.groupby("slot")["taux"].mean().reindex(grid)
        if s.notna().sum() < 0.6 * len(grid):               # journée trop incomplète
            continue
        s = s.interpolate(limit=3, limit_area="inside")      # petits trous (≤ 15 min)
        for slot, v in s.items():
            rows.append({"site": site, "jour": jour, "slot": int(slot), "taux": v})
    return pd.DataFrame(rows)


def split_days(series: pd.DataFrame) -> dict:
    """Pour chaque site : 70 % des jours en apprentissage, 30 % en test (au hasard, graine fixe)."""
    rng = np.random.default_rng(SEED)
    split = {}
    for site, g in series.groupby("site"):
        days = np.array(sorted(g["jour"].unique()))
        rng.shuffle(days)
        n_test = max(1, int(round(0.3 * len(days))))
        for d in days[:n_test]:
            split[(site, d)] = "test"
        for d in days[n_test:]:
            split[(site, d)] = "train"
    return split


# --------------------------------------------------------------------------- méthodes
def make_examples(series, profiles, h):
    """Exemples (situation à l'instant t -> taux à t + h) pour tous les jours."""
    k = h // STEP_MIN
    out = []
    for (site, jour), g in series.groupby(["site", "jour"]):
        y = g.sort_values("slot")["taux"].to_numpy()
        slots = g.sort_values("slot")["slot"].to_numpy()
        key = f"{site}|{g['type_jour'].iloc[0]}"
        if key not in profiles:
            continue
        prof = profiles[key].reindex(slots).interpolate(limit_direction="both").to_numpy()
        for i in range(6, len(y) - k):                      # au moins 30 min d'historique
            if np.isnan(y[i]) or np.isnan(y[i + k]) or np.isnan(y[i - 3]) or np.isnan(y[i - 6]):
                continue
            out.append({"site": site, "jour": jour, "slot": slots[i], "y_t": y[i],
                        "d15": y[i] - y[i - 3], "d30": y[i] - y[i - 6],
                        "p_t": prof[i], "p_h": prof[i + k], "cible": y[i + k]})
    return pd.DataFrame(out)


def features(ex):
    angle = 2 * np.pi * ex["slot"] / (24 * 60)
    return np.column_stack([ex["y_t"], ex["d15"], ex["d30"], ex["p_h"], ex["p_h"] - ex["p_t"],
                            np.sin(angle), np.cos(angle)])


def predict_all(ex, h, reg=None):
    preds = {
        "persistance": ex["y_t"],
        "tendance": ex["y_t"] + ex["d30"] * (h / 30),
        "profil horaire": ex["p_h"],
        "profil corrigé": ex["y_t"] + (ex["p_h"] - ex["p_t"]),
    }
    if reg is not None:
        preds["régression"] = reg.predict(features(ex))
    return {m: np.clip(np.asarray(p, float), 0, 1) for m, p in preds.items()}


# --------------------------------------------------------------------------- script
def main() -> None:
    series = load_series()
    split = split_days(series)
    series["split"] = [split[(s, d)] for s, d in zip(series["site"], series["jour"])]
    train = series[series["split"] == "train"]
    n_days = series.groupby("split")["jour"].nunique() if False else \
        series.drop_duplicates(["site", "jour"]).groupby("split").size()
    print(f"Journées utilisables : {int(n_days.sum())} "
          f"(apprentissage {int(n_days.get('train', 0))}, test {int(n_days.get('test', 0))})")

    # Profils horaires : moyenne des jours d'apprentissage, par site, type de jour
    # (semaine / week-end) et créneau de 5 min
    series["type_jour"] = np.where(pd.to_datetime(series["jour"]).dt.day_of_week >= 5, "weekend", "semaine")
    train = series[series["split"] == "train"]
    profiles = {f"{site}|{tj}": g.groupby("slot")["taux"].mean()
                for (site, tj), g in train.groupby(["site", "type_jour"])}

    results, regs, example_preds = [], {}, None
    for h in HORIZONS:
        ex = make_examples(series, profiles, h)
        ex["split"] = [split[(s, d)] for s, d in zip(ex["site"], ex["jour"])]
        tr, te = ex[ex["split"] == "train"], ex[ex["split"] == "test"]
        reg = LinearRegression().fit(features(tr), tr["cible"])
        regs[h] = reg
        preds = predict_all(te, h, reg)
        for m, p in preds.items():
            err = np.abs(p - te["cible"].to_numpy()) * 100
            results.append({"horizon_min": h, "methode": m, "site": "TOUS", "mae_points": round(err.mean(), 2)})
            for site in sorted(te["site"].unique()):
                mask = (te["site"] == site).to_numpy()
                results.append({"horizon_min": h, "methode": m, "site": site,
                                "mae_points": round(err[mask].mean(), 2)})
        if h == 30:
            example_preds = (te, preds)

    res = pd.DataFrame(results)
    out_dir = ROOT / "results"
    res.to_csv(out_dir / "prevision_resultats.csv", index=False)
    table = res[res["site"] == "TOUS"].pivot(index="methode", columns="horizon_min", values="mae_points")
    table.columns = [f"{c} min" for c in table.columns]
    print("\nErreur absolue moyenne (points de %) sur les journées de test :")
    print(table.sort_values("30 min").to_string())

    # Exemple : une journée de test du site PUCPR (ou du premier site), horizon 30 min
    te, preds = example_preds
    site0 = "PUCPR" if "PUCPR" in set(te["site"]) else te["site"].iloc[0]
    day0 = te[te["site"] == site0].groupby("jour").size().idxmax()
    mask = ((te["site"] == site0) & (te["jour"] == day0)).to_numpy()
    t = (te["slot"].to_numpy()[mask] + 30) / 60
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t, te["cible"].to_numpy()[mask] * 100, "k-", lw=2, label="réel")
    for m in ["persistance", "profil corrigé", "régression"]:
        ax.plot(t, preds[m][mask] * 100, lw=1.2, label=f"prévu à 30 min : {m}")
    ax.set_xlabel("Heure"); ax.set_ylabel("Taux d'occupation (%)")
    ax.set_title(f"Prévision à 30 min — {site0}, {day0} (journée de test)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "prevision_exemple.png", dpi=150); plt.close(fig)

    # Statistiques d'occupation par heure (tous les jours)
    series["heure"] = series["slot"] // 60
    hourly = series.groupby(["site", "heure"])["taux"].mean().unstack(0) * 100
    hourly.round(1).to_csv(out_dir / "occupation_par_heure.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    for site in hourly.columns:
        ax.plot(hourly.index, hourly[site], "o-", label=site)
    ax.set_xlabel("Heure"); ax.set_ylabel("Taux d'occupation moyen (%)")
    ax.set_title("Occupation moyenne par heure (historique PKLot)")
    ax.set_xticks(hourly.index); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "occupation_par_heure.png", dpi=150); plt.close(fig)
    print("\nTaux d'occupation moyen par heure (%) :")
    print(hourly.round(1).to_string())

    # Modèle pour l'application web
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    json.dump({
        "pas_minutes": STEP_MIN,
        "profils": {key: {int(k): round(float(v), 4) for k, v in p.items()} for key, p in profiles.items()},
        "regression": {str(h): {"coef": [float(c) for c in r.coef_], "intercept": float(r.intercept_)}
                       for h, r in regs.items()},
        "variables": ["taux", "variation 15 min", "variation 30 min", "profil à l'heure visée",
                      "variation du profil", "sin(heure)", "cos(heure)"],
        "occupation_par_heure": {site: {int(k): round(float(v), 1) for k, v in hourly[site].items()}
                                 for site in hourly.columns},
    }, open(models_dir / "prevision.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    print("\nFichiers : results/prevision_resultats.csv, prevision_exemple.png, "
          "occupation_par_heure.csv/.png, models/prevision.json")


if __name__ == "__main__":
    main()
