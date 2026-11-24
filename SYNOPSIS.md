# FICHE DE CADRAGE : SYNOPSIS DU PROJET MLOPS (SESSION 2026–2027)

---

## 1. Informations Générales & Équipe

* **Titre du Projet :** **FireWatch TN** — Détection précoce de fumée et de flammes en temps réel par YOLO pour la prévention des feux de forêt
* **Axe choisi :** Axe 3 — Détection d'Objets en Temps Réel (YOLO)
* **Taille du groupe :** 4 étudiants (périmètre enrichi : comparaison YOLOv8n vs YOLO11s, monitoring Prometheus avec détection de dérive, réentraînement Prefect, déploiement Canary)
* **Membres de l'équipe :**
  1. **Étudiant 1 (Lead Data & DVC) :** Amine Nait Slimene — données, DVC, reproductibilité
  2. **Étudiant 2 (Lead Serving & CI/CD) :** Themer Souli — FastAPI, Docker, GitHub Actions
  3. **Étudiant 3 (Lead Modeling & MLflow) :** Haythem Aziza — entraînement YOLO, MLflow, ONNX
  4. **Étudiant 4 (Lead Observabilité & SRE) :** Mohamed Aziz Ben Hssine — dérive, Prometheus, Prefect
* **Lien vers le Dépôt GitHub :** https://github.com/AmineNait505/firewatch-tn

---

## 2. Problématique Métier & Cas d'Usage

* **Contexte Business :** La Tunisie fait face à des feux de forêt de plus en plus fréquents et étendus : plus de **15 000 hectares** ont brûlé durant l'été 2026, soit une hausse de plus de 500 % par rapport à 2025 [1], et près de **90 000 hectares** ont été détruits entre 2011 et 2025 [2]. Une forêt brûlée peut mettre jusqu'à **80 ans** à se régénérer [3]. Aujourd'hui, la détection repose largement sur la surveillance humaine (vigies, signalements citoyens) : chaque minute de retard rend le feu plus difficile à maîtriser.
* **Décision assistée ou automatisée :** Le système analyse en continu les flux de caméras de surveillance (tours de guet, routes forestières). Dès qu'une **fumée** (signe le plus précoce) ou une **flamme** est détectée, une **alerte** est envoyée à l'opérateur de la Protection Civile / Direction Générale des Forêts avec l'image annotée, l'identifiant de la caméra et le score de confiance. L'opérateur **confirme et déclenche l'intervention** (humain dans la boucle).
* **Objectif métier quantifié (KPI) :** Détecter **≥ 90 % des départs de feu** (fumée ou flamme) avec un **taux de fausses alertes < 5 %** sur les scènes sans feu, et une alerte émise en **< 1 seconde** après réception de l'image.

---

## 3. Formulation Machine Learning & Choix du Dataset

* **Type de problème ML :** Détection d'objets multi-classes (bounding boxes) — 2 classes
* **Variable Cible (`Target`) :** Boîtes englobantes au format YOLO (`class x_center y_center width height`, coordonnées normalisées) avec `0 = smoke` (fumée), `1 = fire` (flamme). Une image sans fichier d'annotation = scène négative (ni feu ni fumée).
* **Source du Dataset :** **D-Fire** — https://github.com/gaiasd/DFireDataset
* **Volume et dimensions :** **21 527 images** RGB : 1 164 feu seul, 5 867 fumée seule, 4 658 feu + fumée, 9 838 négatives (scènes pouvant être confondues avec du feu/de la fumée) ; **26 557 boîtes** (14 692 *fire*, 11 865 *smoke*) [4]. Split officiel : 17 221 train / 4 306 test ; nous extrayons 10 % du train pour la validation (≈ 15 500 / 1 720 / 4 306).
* **Caractéristiques des données (équivalent des « variables prédictives » pour l'image) :**
  * *Entrée :* pixels RGB redimensionnés en 640×640, normalisés [0, 1]
  * *Facteurs de variabilité :* jour / nuit, distance (fumée lointaine de petite taille), brouillard, nuages, coucher de soleil, lumières artificielles (sources de faux positifs)
* **Métriques ML cibles :**
  * **mAP@0.5 ≥ 0.78** (baseline publique YOLOv8n sur D-Fire : 0.754 [5]) et **mAP@[.5:.95]** rapporté par classe
  * **Recall classe `smoke` ≥ 0.85** (priorité à la détection précoce)
  * **Taux de fausses alertes ≤ 5 %** sur les images négatives du test
  * **Latence d'inférence < 100 ms / image** (ONNX Runtime, CPU)
* **Démarche expérimentale :** Baseline **YOLOv8n** → modèle avancé **YOLOv11s** fine-tuné (augmentations Mosaic, HSV, flou ; ajustement du seuil de confiance et de l'IoU du NMS) → comparaison tracée dans MLflow → export **ONNX** (FP32 vs FP16/INT8).

---

## 4. Architecture MLOps Prévisionnelle

| Composant MLOps | Outil & Configuration retenue |
|---|---|
| **Versioning Données** | DVC (`data/raw` + checkpoints `.pt`) avec remote DagsHub, pipeline `dvc.yaml` (prepare → train → evaluate → export) |
| **Tracking & Registry** | MLflow Tracking Server local (`http://127.0.0.1:5000`) : hyperparamètres, mAP, courbes PR, matrices de confusion ; Model Registry (*Staging* / *Production*) |
| **Optimisation Modèle** | Export ONNX + inférence ONNX Runtime ; comparaison FP32 / FP16 / INT8 |
| **Microservice Inférence** | API REST FastAPI asynchrone (`/health`, `/model/metadata`, `/predict`, `/predict/visualize`), Swagger sur `/docs` |
| **Validation des données** | Schémas Pydantic stricts (entrées/sorties), erreurs HTTP 400 (image invalide) / 503 (modèle non chargé) |
| **Frontend** | React + TailwindCSS : drag & drop, galerie d'exemples, webcam / vidéo, boîtes colorées par classe sur canvas, latence client/serveur |
| **Packaging & Isolation** | Dockerfiles multi-stage non-root (backend, frontend) + `docker-compose.yml` (API, frontend, MLflow) |
| **Intégration Continue (CI)** | GitHub Actions : lint (`flake8`, `black`, `eslint`) + Pytest + build Docker |
| **Rapports CML** | Publication des métriques et courbes PR en commentaire de PR *(prévu Jalon 3–4)* |
| **Orchestration** | Prefect 3.x : Flow de réentraînement (tasks : pull DVC → train → evaluate → register) *(prévu Jalon 4)* |
| **Déploiement Continu** | Stratégie **Canary** : nouveau modèle servi sur une fraction du trafic avant promotion *(prévu Jalon 4)* |
| **Surveillance de Dérive** | Tests KS sur statistiques d'image, χ² sur la distribution des classes prédites, PSI sur les scores de confiance |
| **Export Métriques** | Endpoint `/metrics` au format OpenMetrics Prometheus (latence, nb d'alertes, drift) |
| **Boucle de Rétroaction** | Déclenchement automatique du Flow Prefect de réentraînement si `drift_share >= 0.30` |

---

## 5. Scénario de Dérive de Données (Data Drift) Simulé

* **Quelles variables vont dériver en production ?** Les conditions de prise de vue : **baisse de luminosité** (crépuscule / nuit), **perte de contraste** (brouillard, brume de chaleur), **dominante orangée** (coucher de soleil, source majeure de fausses alertes) et **dégradation de qualité** (compression JPEG des caméras bas coût).
* **Méthode d'injection de la dérive :** Module `DriftSimulator` appliquant aux images de test des transformations paramétrables : assombrissement (gamma), voile de brouillard, décalage de teinte (HSV), flou gaussien et compression JPEG.
* **Grandeurs surveillées :** luminosité moyenne, contraste, saturation, netteté (variance du Laplacien) par image ; distribution des classes prédites et des scores de confiance.
* **Seuil d'alerte :** PSI ≥ 0.20 sur une grandeur clé (ex. luminosité) ou proportion de grandeurs en dérive (`drift_share`) ≥ 30 % (test KS, p < 0.05).
* **Comportement autonome du système :** Émission d'une alerte Prometheus, puis appel automatique du Flow Prefect de réentraînement (avec augmentations ciblées nuit/brouillard) et enregistrement du nouveau modèle en *Staging* dans le Model Registry ; promotion en *Production* uniquement si le mAP et le recall `smoke` ne régressent pas.

---

## 6. Planning Prévisionnel & Validation Enseignant

* [ ] **Jalon 1 (S2) :** Dépôt initialisé, Synopsis validé, Dataset D-Fire importé sous DVC
* [ ] **Jalon 2 (S4) :** Pipeline DVC + MLflow fonctionnels, baseline YOLOv8n vs YOLOv11s, 1ers tests Pytest
* [ ] **Jalon 3 (S5) :** Export ONNX, API FastAPI opérationnelle, Dockerfile validé, Workflow CI actif
* [ ] **Jalon 4 (S6) :** Frontend React connecté, Flow Prefect orchestré, détection de drift & Prometheus
* [ ] **Jalon Final (S8) :** Tag `v1.0-release`, Rapport PDF (LaTeX) et Soutenance

> **Avis de l'Enseignant :** `[  ] VALIDÉ  /  [  ] À REVOIR`
> **Commentaires :**

---

**Références**
[1] Webdo, « Incendies : Plus de 15.000 hectares brûlés cet été, en hausse de 500% », 9 sept. 2026.
[2] Business News, « Feux de forêt : 4.800 hectares détruits en 2025… », 12 juin 2026.
[3] AllAfrica / La Presse, « Forêts incendiées au pays - Jusqu'à 80 ans pour se régénérer », 25 juil. 2026.
[4] de Venâncio et al., *D-Fire: an image dataset for fire and smoke detection*, https://github.com/gaiasd/DFireDataset
[5] Modèle YOLOv8n fine-tuné sur D-Fire, https://huggingface.co/rabahdev/fire-smoke-yolov8n (mAP@50 = 0.754 sur le test D-Fire).
