# Smart Parking — gestion et réservation de places de parking par vision

Projet universitaire du Master ISERT, FST Mohammedia (Université Hassan II de Casablanca), année 2026-2027.
Encadrante : Pr. Ilham EL MOURABIT. Binôme : **Zakaria BCHIRI** et **Younes ALAM**.

Le système filme un parking avec une caméra fixe et :

1. **localise automatiquement les places** à partir du marquage au sol, sur une vue de dessus obtenue par **homographie**, sans dessiner aucune zone à la main ;
2. **classe chaque place** (libre ou occupée) avec un **CNN** léger entraîné sur le jeu de données public **PKLot**, comparé à une méthode classique (densité de contours de Canny) ;
3. détecte les **véhicules mal garés**, à cheval sur deux places (extension choisie) ;
4. affiche un **plan vu de dessus en temps réel** dans une **application web Flask**, qui permet de **réserver** une place libre et montre les **statistiques par heure** ;
5. **prévoit** le taux d'occupation à 15, 30 et 60 minutes (extension obligatoire).

## Principaux résultats

| Mesure | Résultat |
|---|---|
| CNN sur le test PKLot (journées jamais vues) | **F1 = 0,9989** (8 erreurs sur 7 474 vignettes) |
| Méthode classique (densité de contours) | F1 = 0,8523, soit un **gain du CNN de +0,147** |
| F1 du CNN par météo (soleil / nuageux / pluie) | 0,999 / 0,996 / 1,000 |
| Localisation automatique (marquage visible) | 12 places sur 12 (`parking_1voiture`), 11 sur 12 (`parking_reel`) |
| Erreur de l'homographie | 0,17 à 0,29 m |
| 3 vidéos réelles : rappel / F1 (toutes places) | **0,996** / 0,715 |
| 3 vidéos réelles : F1 sans les places masquées par un véhicule | **0,937** |
| Véhicule mal garé (VW à cheval sur les places 6 et 7) | détecté sur **98 %** des images |
| Prévision à 30 min (profil corrigé contre persistance) | erreur **−31 %** |
| Cadence sur CPU | 21 à 24 images/s sans balayage des rangées, 2,4 à 3,1 images/s avec |

Le rapport complet se trouve dans `rapport/Rapport_Smart_Parking.pdf`.

## Structure du dépôt

```
smart-parking/
├── src/                scripts Python (voir le tableau ci-dessous)
├── app.py              application web Flask
├── templates/          page HTML de l'application
├── static/             CSS et JavaScript de l'application
├── models/             cnn_best.pt (CNN entraîné), prevision.json (paramètres de la prévision)
├── config/             calibration et places des 3 vidéos (fichiers JSON)
├── results/            tableaux CSV et figures produits par les scripts
├── rapport/            rapport LaTeX (main.tex, chapitres/, figures/)
├── database/           données, non versionnées (PKLot et vidéos, voir plus bas)
├── requirements.txt
└── README.md
```

| Script (`src/`) | Rôle |
|---|---|
| `build_index.py` | index de PKLot : une ligne par image (site, météo, date, places libres et occupées) |
| `prepare_dataset.py` | nettoyage, séparation par date, vignettes 64 × 64 redressées et équilibrées |
| `model.py` | architecture du CNN (3 blocs de convolution, 286 034 paramètres) |
| `train_cnn.py` | entraînement du CNN |
| `evaluate_cnn.py` | évaluation sur le test : métriques par météo et par site, matrices de confusion, erreurs |
| `baseline_classic.py` | méthode classique (densité de contours) et comparaison avec le CNN |
| `show_classic_steps.py` | figure des étapes de la méthode classique |
| `draw_parking.py` | dessine les places annotées d'une image PKLot |
| `calibrate.py` | calibration d'une caméra par clics sur le marquage au sol |
| `homography.py` | calcul de l'homographie, vue de dessus, erreurs de calibration |
| `localize_places.py` | localisation automatique des places à partir du marquage blanc |
| `transfer_places.py` | report d'un plan de places (en mètres) vers une autre position de caméra |
| `run_video.py` | système complet sur une vidéo : CNN, véhicules mal garés, lissage, plan 2D |
| `plan2d.py` | dessin du plan vu de dessus |
| `forecast.py` | prévision du taux d'occupation et statistiques par heure |

## Installation (Windows, PowerShell)

Prérequis : Python 3.12 et Git.

```powershell
git clone https://github.com/parkingsmart01-sketch/smart-parking.git
cd smart-parking
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` installe PyTorch en version CPU : aucune carte graphique n'est nécessaire.
Versions testées : Python 3.12.10, NumPy 2.5.5, OpenCV 5.1.0, pandas 3.1.1, scikit-learn 1.9.1, PyTorch 2.15.0 (CPU), torchvision 0.29.2, Flask 3.

Si PowerShell refuse d'activer l'environnement, lancer une fois :
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Données (non incluses dans le dépôt)

**PKLot** (plus de 2 Go) : à télécharger depuis le site officiel, puis à extraire dans `database/PKLot/` de façon à obtenir :

```
database/PKLot/PKLot/<site>/<météo>/<date>/*.jpg + *.xml
```

avec les sites `PUCPR`, `UFPR04` et `UFPR05`, et les météos `Sunny`, `Cloudy` et `Rainy`.

**Vidéos du parking réel** : parking du magasin Decathlon d'Aïn Sebaâ (Casablanca), filmées le dimanche 6 décembre 2026. Elles sont trop lourdes pour Git et doivent être placées dans `database/videos/` :

| Fichier | Contenu | Heure |
|---|---|---|
| `parking_reel.mp4` | 3 voitures, dont une VW mal garée | 16 h 57 |
| `parking_1voiture.mp4` | 1 voiture (Dacia) | 16 h 50 |
| `parking_vide.mp4` | parking vide, plein soleil, fortes ombres | 13 h 52 |

Les fichiers de calibration et de places de ces vidéos sont versionnés dans `config/`. Pour les utiliser, copier ceux de la vidéo voulue dans `database/videos/` :

```powershell
Copy-Item config\parking_1voiture_* database\videos\
```

## Exécution

Toutes les commandes se lancent **depuis la racine du projet**, avec l'environnement virtuel activé : `(venv)` doit apparaître au début de la ligne.
Le modèle entraîné `models/cnn_best.pt` est fourni, donc l'étape 1 n'est nécessaire que pour refaire l'entraînement.

### 1. Classification sur PKLot

| Ordre | Commande | Résultat | Durée (CPU) |
|---|---|---|---|
| 1 | `python src\build_index.py` | `results/pklot_index.csv` | ~10 min |
| 2 | `python src\prepare_dataset.py` | vignettes dans `database/patches/` | ~25 min |
| 3 | `python src\train_cnn.py` | `models/cnn_best.pt`, courbes d'apprentissage | ~2 h 30 |
| 4 | `python src\evaluate_cnn.py` | métriques, matrices de confusion, erreurs | ~5 min |
| 5 | `python src\baseline_classic.py` | méthode classique et comparaison | ~5 min |

### 2. Installation d'une caméra (une fois par position de caméra)

```powershell
# a) calibration : cliquer sur les points du marquage (inutile si le JSON de calibration existe déjà)
python src\calibrate.py database\videos\parking_1voiture.mp4

# b) homographie et vue de dessus
python src\homography.py database\videos\parking_1voiture_calibration.json

# c) localisation automatique des places
python src\localize_places.py database\videos\parking_1voiture_calibration.json
```

Si le marquage est illisible sur une vidéo (cas de `parking_vide`, image saturée par le soleil), on reporte le plan trouvé sur une autre vidéo du même parking :

```powershell
python src\transfer_places.py database\videos\parking_1voiture_places_auto.json database\videos\parking_vide_calibration.json
```

### 3. Système complet sur une vidéo

```powershell
python src\run_video.py database\videos\parking_reel.mp4 --places database\videos\parking_reel_places_auto.json --calib database\videos\parking_reel_calibration.json
python src\run_video.py database\videos\parking_1voiture.mp4 --places database\videos\parking_1voiture_places_auto.json --calib database\videos\parking_1voiture_calibration.json
python src\run_video.py database\videos\parking_vide.mp4 --places database\videos\parking_vide_places_plan.json --calib database\videos\parking_vide_calibration.json
```

Chaque commande produit dans `results/` :
- `<vidéo>_cnn.csv` : l'état de chaque place à chaque image analysée ;
- `<vidéo>_cnn.mp4` : la vidéo annotée ;
- `<vidéo>_demo.mp4` : la caméra et le plan 2D côte à côte.

Options utiles :
- `--step 15` : analyser une image sur 15 ;
- `--smooth 7` : lissage temporel sur 7 images ;
- `--extend 0.5` : agrandir les zones vers le haut, pour une caméra basse ;
- `--seuil-mal-gare 0.3` : seuil de décalage pour déclarer un véhicule mal garé ;
- `--no-stab` : désactiver la compensation des mouvements de la caméra.

### 4. Prévision

```powershell
python src\forecast.py
```

Résultats : `results/prevision_resultats.csv`, `prevision_exemple.png`, `occupation_par_heure.png` et `models/prevision.json`.

### 5. Application web

```powershell
python app.py --video parking_reel --heure 10:00
```

Ouvrir ensuite **http://127.0.0.1:5000**. Pour arrêter le serveur : **Ctrl + C**.

- `--video` : `parking_reel`, `parking_1voiture` ou `parking_vide`. La vidéo doit avoir été traitée au préalable par `run_video.py`.
- `--heure` : heure simulée pour la démonstration de la prévision. Sans cette option, c'est l'heure réelle.

L'application rejoue en boucle les résultats de la vidéo choisie. Elle affiche le plan coloré (vert : libre, rouge : occupée, orange : mal garée, bleu : réservée) et la vue caméra. Un clic sur une place verte la réserve pour 15 minutes. Elle montre aussi la prévision à 15, 30 et 60 minutes et l'occupation moyenne par heure.

## Limites connues

- Avec une caméra basse, une voiture **masque la place située derrière elle**, qui est alors vue occupée. C'est la principale source de fausses alarmes.
- Une **ombre d'arbre très dense** peut être confondue avec un véhicule (place 7 de `parking_vide`).
- La localisation exige un **marquage visible**. En plein soleil, l'image sature : on utilise alors `transfer_places.py`.
- La calibration doit être refaite **chaque fois que la caméra bouge**.
- L'application web est une **démonstration** : elle rejoue des résultats enregistrés, sans flux vidéo en direct.

## Auteurs

Zakaria BCHIRI et Younes ALAM, Master ISERT, FST Mohammedia, 2026-2027.

## Vidéo de démonstration

Vidéo de 2 min 09 : [demo/Demo_Smart_Parking.mp4](demo/Demo_Smart_Parking.mp4) (localisation des places, site en direct, trois éclairages, résultats).
