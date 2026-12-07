# Credit Risk ML System

A web-based credit-risk assessment application built with FastAPI, a trained machine-learning model, and an interactive HTML/CSS/JavaScript interface. It returns a default-risk probability and a low-risk/high-risk classification.

## Project contents

- `Credit_Risk.ipynb` — original model development and explainability notebook.
- `credit_risk_dataset.csv` — original training dataset.
- `main.py` — FastAPI prediction service and static frontend server.
- `static/` — original browser interface assets.
- `render.yaml` — Render deployment blueprint.

## Upstream attribution

The original project is [tanishq-latent/Credit-Risk-Assesment-using-SHAP](https://github.com/tanishq-latent/Credit-Risk-Assesment-using-SHAP). The notebook, dataset, and frontend are copied from that public repository. The trained model artifacts are fetched at startup from a pinned upstream commit rather than duplicated here.

## How it works

1. The applicant enters financial, employment, and credit-history details.
2. FastAPI validates the request.
3. The pre-trained model calculates default probability.
4. The configured decision threshold determines the risk class.
5. The browser displays the probability, threshold, and result.

## Run locally

Requires Python 3.11.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. API documentation is available at http://127.0.0.1:8000/docs and health status at http://127.0.0.1:8000/health.

## Deploy on Render

This repository includes `render.yaml`. In Render, choose **New + → Blueprint**, connect this GitHub repository, and deploy the detected `credit-risk-assessment` service. Render installs the dependencies and starts Uvicorn using the configured port.

The two trained model artifacts are downloaded from the pinned upstream GitHub commit when the service starts. The first startup therefore needs outbound access to GitHub and may take a little longer.

## Important notes

- This is a demonstration model, not a credit decision or financial recommendation.
- Model predictions depend on the quality and distribution of the training data.
- The app does not store applicant submissions.
- Keep the upstream model artifacts available; the service downloads them at startup if they are not already present.

## API

- `GET /health` — service and model readiness.
- `POST /predict` — predicts default probability and risk class.

Example request:

```json
{
  "person_age": 30,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```
