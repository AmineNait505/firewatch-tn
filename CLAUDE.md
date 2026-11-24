# CLAUDE.md — FireWatch TN

## What this project is
University module project (TEK-UP, cycle ingénieur IA & Data Science, module "Deep Learning Avancé — MLOps", teacher: Haythem Ghazouani).
**FireWatch TN**: early wildfire detection (smoke + fire) on surveillance-camera images with YOLO, served by FastAPI + ONNX Runtime, with a React frontend.
Axis chosen: **Axe 3 — Object detection (YOLO)**. Dataset: **D-Fire** (21,527 images, YOLO format, classes `0 = smoke`, `1 = fire`; images without a label file are negatives).

Business purpose (the teacher insists on it): Tunisia lost 15,000+ ha of forest in summer 2026. The system alerts civil protection as early as possible; smoke recall matters more than anything, while keeping false alarms low.

Reference documents (read them when a requirement is unclear):
- `docs/Guide_Projet_Deep_Learning_Avance_MLops.pdf`: official guide (requirements, repo structure, grading /20)
- `docs/TEMPLATE_SYNOPSIS_PROJET.md`: synopsis template; the filled version is `SYNOPSIS.md`

## Mandatory requirements (from the guide)
- FastAPI with Swagger on `/docs`, strict Pydantic schemas, endpoints `GET /health`, `GET /model/metadata`, `POST /predict`, `POST /predict/visualize`; HTTP 400 for invalid images, 503 when the model isn't loaded.
- React frontend with TailwindCSS (or shadcn/ui): drag & drop, gallery of example images, webcam, animated confidence bars, boxes drawn per class on a canvas, client-side + server-side latency in ms.
- DVC for data and model weights (never commit data or weights to Git), MLflow tracking + Model Registry, ONNX export + ONNX Runtime.
- Multi-stage Dockerfiles (backend + frontend), `docker-compose up --build` runs everything.
- GitHub Actions: lint (flake8 / black / eslint), pytest, Docker build.
- Final defence is 100% technical (live demo, MLflow, DVC, CI, code review, no slides). Report in LaTeX.

## Commands
```bash
pip install -r requirements.txt          # training / MLOps env
dvc repro                                # prepare -> train -> evaluate (+ ONNX export)
dvc metrics show && dvc params diff
mlflow ui --backend-store-uri sqlite:///mlflow.db
cd backend && pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
pytest -v
flake8 src backend/app backend/tests && black --check src backend/app backend/tests
```

## Conventions
- `params.yaml` is the single source of hyperparameters; scripts read it, never hard-code values.
- Run training scripts as modules from the repo root: `python -m src.models.train`.
- Anti data-leakage: the official D-Fire test split is never resampled or augmented; validation comes from train only (`src/data/prepare.py`).
- Code, comments and commit messages in English; user-facing docs (`README.md`, `SYNOPSIS.md`, report) in French.
- Black line length 100; keep flake8 and black clean, they run in CI.
- Add or update pytest tests with every backend change.

## Rules for Claude
- **Never `git push`, create a GitHub repo, or run `dvc push` without asking me first.**
- Before any commit, show me `git status` and check that no images, `.pt`, `.onnx`, `mlflow.db` or `mlruns/` are staged.
- Do not delete files in `data/` or `models/` without asking.
- No GPU on my laptop: long trainings run on Google Colab/Kaggle; locally only use tiny smoke tests (e.g. `epochs: 1`, small subset).
- Explain what you did in short terms; I need to understand every part for individual questions during the defence.

## Status (24 Nov 2026)
Done: structure, `SYNOPSIS.md`, DVC pipeline (`dvc.yaml`, tested on synthetic data), train/evaluate scripts with MLflow + ONNX + Model Registry, FastAPI backend (14 passing tests), Dockerfile + compose (backend + MLflow), CI workflows.
To do: download D-Fire + `dvc add`, configure a shared DVC remote, real baseline YOLOv8n vs YOLO11s on GPU, React frontend + its Dockerfile, data-drift simulation + Prometheus `/metrics` + Prefect retraining flow, LaTeX report.
Milestones: validation 1 on 24 Nov 2026, validation 2 the following week, final defence at the last session of the module.
