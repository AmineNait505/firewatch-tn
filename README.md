# FireWatch TN 🔥 — Détection précoce des feux de forêt par YOLO

Système de détection en temps réel de **fumée** et de **flammes** sur des images de caméras de
surveillance, pour alerter la Protection Civile avant qu'un départ de feu ne se propage.
Projet du module *Deep Learning Avancé — MLOps* (TEK-UP, 2026–2027), **Axe 3 : détection d'objets YOLO**.

Voir [`SYNOPSIS.md`](SYNOPSIS.md) pour la problématique métier, les KPI et le scénario de dérive.

## Architecture

```
D-Fire (21 527 images) ──► DVC ──► prepare ──► train (YOLO + MLflow) ──► evaluate + export ONNX
                                                                               │
                         Navigateur ◄── React (Jalon 4) ◄── FastAPI + ONNX Runtime ◄┘
```

| Composant | Outil |
|---|---|
| Versioning données & modèles | DVC (`data/raw.dvc`, `dvc.yaml`, `dvc.lock`) |
| Tracking & Model Registry | MLflow (`sqlite:///mlflow.db`, modèle enregistré `firewatch-yolo`) |
| Modèle | Ultralytics YOLOv8n (baseline) → YOLO11s (modèle avancé) |
| Optimisation | Export ONNX + inférence ONNX Runtime |
| API | FastAPI + Pydantic (`/health`, `/model/metadata`, `/predict`, `/predict/visualize`) |
| Conteneurs | Dockerfile multi-stage non-root + `docker-compose.yml` |
| CI | GitHub Actions : flake8, black, pytest, build Docker |

## Structure du dépôt

```
.github/workflows/   ci-tests.yml, docker-build.yml
data/raw/            dataset D-Fire (suivi par DVC, jamais dans Git)
data/processed/      split train/val/test + data.yaml (sortie DVC)
src/data/prepare.py  split train/val sans fuite de données
src/models/train.py  entraînement YOLO + tracking MLflow
src/models/evaluate.py  métriques test, taux de fausses alertes, export ONNX, Model Registry
backend/app/         API FastAPI (main.py, schemas.py, inference.py)
backend/tests/       tests Pytest (API + pré/post-traitement)
models/              best.pt, best.onnx (DVC), metadata.json
reports/             data_stats.json, train_run.json, metrics.json (métriques DVC)
params.yaml          hyperparamètres de tout le pipeline
dvc.yaml             pipeline reproductible prepare → train → evaluate
```

## Démarrage rapide

### 1. Environnement
```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Données (DVC)
Première fois (créateur du dépôt) : télécharger D-Fire depuis https://github.com/gaiasd/DFireDataset
et le décompresser dans `data/raw/` (`data/raw/train/{images,labels}`, `data/raw/test/{images,labels}`), puis :
```bash
dvc add data/raw
git add data/raw.dvc data/.gitignore && git commit -m "Track D-Fire with DVC"
dvc remote add -d storage <remote>     # dossier local, Google Drive ou DagsHub
dvc push
```
Membres de l'équipe :
```bash
git clone <repo> && cd firewatch-tn
dvc pull
```

### 3. Pipeline complet (entraînement)
```bash
dvc repro              # prepare → train → evaluate (ne relance que ce qui a changé)
dvc metrics show       # mAP, recall, taux de fausses alertes, latence ONNX
dvc params diff        # comparaison des hyperparamètres avec le dernier commit
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```
Pour lancer l'expérience « modèle avancé » : changer `train.model` en `yolo11s.pt` dans `params.yaml`,
relancer `dvc repro` et comparer les deux runs dans MLflow.

### 4. API
```bash
cd backend
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000           # Swagger : http://localhost:8000/docs
pytest -v
```

### 5. Docker
```bash
dvc pull models/production.dvc frontend/public/examples.dvc   # modèle + images de la galerie
docker-compose up --build        # site :5173, API :8000, MLflow :5000, Prometheus :9090
```

### 6. Dérive et réentraînement
```bash
python -m src.monitoring.simulate night      # images de nuit : l'alerte DataDrift se déclenche
python -m src.flows.retrain --smoke-test     # flow Prefect (entraînement minuscule, sur CPU)
```
Voir `docs/GUIDE_DEMO_MLOPS.md`.

## Entraîner sur Google Colab (GPU gratuit)
```python
!git clone https://github.com/<org>/firewatch-tn.git
%cd firewatch-tn
!pip install -q -r requirements.txt
# récupérer les données : dvc pull (remote Drive/DagsHub) ou télécharger D-Fire dans data/raw
!sed -i 's/device: ""/device: "0"/' params.yaml
!dvc repro
# récupérer mlflow.db, mlruns/, dvc.lock, reports/ et models/ puis commit + dvc push
```

## Avancement (validation 1)

| Élément | État |
|---|---|
| Sujet, axe, dataset, KPI (`SYNOPSIS.md`) | ✅ |
| Structure du dépôt conforme au guide | ✅ |
| DVC : données + pipeline `dvc.yaml` | ✅ (à exécuter sur le dataset complet) |
| Split train/val/test sans fuite de données | ✅ |
| Entraînement YOLO + tracking MLflow | ✅ modèle final YOLO11s : mAP50 0,773 sur le test |
| Évaluation test + taux de fausses alertes + export ONNX + Model Registry | ✅ code testé |
| API FastAPI (4 endpoints, Pydantic, erreurs 400/503) | ✅ |
| Tests Pytest (API et dérive : 24, données et métriques : 8) | ✅ |
| CI GitHub Actions (lint + tests + build Docker) | ✅ |
| Dockerfiles multi-stage + docker-compose (API, site, MLflow) | ✅ |
| Comparaison YOLOv8n vs YOLO11s | ⏳ Jalon 2 |
| Frontend React (upload, galerie, webcam, boîtes, latence) | ✅ |
| Simulation de dérive, Prometheus, Prefect | ✅ (déploiement Canary et CML : à faire) |
| Rapport LaTeX | ⏳ Final |
