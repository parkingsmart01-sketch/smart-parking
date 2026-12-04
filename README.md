# Système intelligent de gestion et de réservation de places de parking par vision

Projet universitaire – Master ISERT, FST Mohammedia (Université Hassan II de Casablanca)
Encadrante : Pr. Ilham EL MOURABIT
Binôme : **Zakaria BCHIRI** et **Younes ALAM**

## Objectif

Détecter automatiquement les places d'un parking filmé, déterminer leur état (libre ou occupée)
avec un CNN, les afficher sur un plan vu de dessus (homographie) et permettre la réservation
d'une place libre sur une page web Flask.

## État d'avancement

| Partie | État |
|---|---|
| Préparation du dataset PKLot | ✅ terminé |
| CNN libre / occupée | ✅ terminé (F1 test = 0,9989) |
| Méthode classique de référence (densité de contours) | ✅ terminé (F1 test = 0,8523) |
| Localisation automatique des places | ⏳ à faire |
| Homographie (plan vu de dessus) | ⏳ à faire |
| Test sur la vidéo réelle | ⏳ à faire |
| Application Flask + prévision d'occupation | ⏳ à faire |
| Extension : véhicules mal garés | ⏳ à faire |

## Structure du dépôt

```
smart-parking/
├── src/            scripts Python
├── models/         CNN entraîné (cnn_best.pt)
├── results/        tableaux (CSV) et figures produits par les scripts
├── templates/      pages HTML de l'application Flask
├── static/         CSS / JavaScript de l'application Flask
├── notebooks/      essais
├── database/       données (non versionnées, voir ci-dessous)
├── requirements.txt
└── README.md
```

## Installation (Windows, PowerShell)

Prérequis : Python 3.12 et Git.

```powershell
git clone <adresse-du-dépôt>
cd smart-parking
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Versions testées : Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0, pandas 3.1.1, scikit-learn 1.9.1,
PyTorch 2.15.0 (CPU), torchvision 0.29.2.

## Données

Le dataset **PKLot** (non inclus dans le dépôt, plus de 2 Go) doit être téléchargé depuis le site
officiel puis extrait dans `database/PKLot/`, de façon à obtenir :

```
database/PKLot/PKLot/<site>/<météo>/<date>/*.jpg + *.xml
```

avec les sites `PUCPR`, `UFPR04`, `UFPR05` et les météos `Sunny`, `Cloudy`, `Rainy`.

## Exécution (depuis la racine du projet)

| Ordre | Commande | Rôle | Durée indicative (CPU) |
|---|---|---|---|
| 1 | `python src\draw_parking.py` | Dessine les places annotées d'une image (vérification) | quelques secondes |
| 2 | `python src\build_index.py` | Index de toutes les images PKLot → `results/pklot_index.csv` | ~10 min |
| 3 | `python src\prepare_dataset.py` | Vignettes 64x64 équilibrées, séparées par date → `database/patches/` | ~25 min |
| 4 | `python src\train_cnn.py` | Entraînement du CNN → `models/cnn_best.pt` | ~2 h 30 |
| 5 | `python src\evaluate_cnn.py` | Évaluation du CNN sur le test (métriques, matrices de confusion) | ~5 min |
| 6 | `python src\baseline_classic.py` | Méthode classique et comparaison avec le CNN | ~5 min |
| 7 | `python src\show_classic_steps.py` | Figure des étapes de la méthode classique | quelques secondes |

Le modèle entraîné `models/cnn_best.pt` est fourni : les étapes 1 à 4 ne sont nécessaires que
pour refaire l'entraînement.

## Principaux résultats (ensemble de test PKLot, 7 474 vignettes)

| Méthode | Accuracy | Précision | Rappel | F1 | Vitesse |
|---|---|---|---|---|---|
| CNN | 0,9989 | 0,9989 | 0,9989 | **0,9989** | 259 vignettes/s |
| Densité de contours | 0,8380 | 0,7829 | 0,9352 | 0,8523 | 1 509 vignettes/s |

F1 du CNN par météo : soleil 0,9987 ; nuageux 0,9959 ; pluie 1,0000.
