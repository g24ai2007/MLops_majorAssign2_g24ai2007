# MLops_majorAssign2_g24ai2007
# MLops_majorAssign2_g24ai2007
# MLOps Major Assignment - Olivetti Faces Decision Tree

## Overview
This repository contains an end-to-end MLOps pipeline for the assignment:
- Train a DecisionTreeClassifier on the Olivetti faces dataset.
- Save model to `savedmodel.pth`.
- Provide test script `test.py` to compute test accuracy.
- Provide a Flask web app to upload and classify images.
- Dockerfile for containerizing the Flask app.
- GitHub Actions CI pipeline that runs `train.py` and `test.py`.

## Files
- `train.py` — trains and saves model (`savedmodel.pth` and `savedmodel_meta.pth`).
- `test.py` — loads model and prints test accuracy.
- `app.py` — Flask web application (expects `savedmodel.pth` in repo).
- `templates/index.html` — upload web form.
- `Dockerfile` — builds container to serve the Flask app.
- `requirements.txt` — Python package requirements.
- `.github/workflows/ci.yml` — GitHub Actions CI workflow.
- `k8s/deployment.yaml` & `k8s/service.yaml` — Kubernetes resources (3 replicas).

## How to run locally
1. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate    # Linux/Mac
   venv\Scripts\activate       # Windows
   pip install -r requirements.txt

