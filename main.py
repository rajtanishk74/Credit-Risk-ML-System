from contextlib import asynccontextmanager
from pathlib import Path
from urllib.request import urlopen
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"

# Pin artifact downloads to the upstream source commit so a later upstream
# change cannot silently replace the model used by this deployment.
UPSTREAM = "https://raw.githubusercontent.com/tanishq-latent/Credit-Risk-Assesment-using-SHAP/ebcaa32853b4465a16205a0f5f15ce76f71c1ea3"
ARTIFACTS = {
    MODEL_PATH: f"{UPSTREAM}/credit_risk_model.pkl",
    THRESHOLD_PATH: f"{UPSTREAM}/best_threshold.pkl",
}

ml_model = {}


def ensure_artifact(path: Path, url: str) -> None:
    if path.exists() and path.stat().st_size > 0:
        return

    temporary_path = path.with_suffix(path.suffix + ".download")
    try:
        with urlopen(url, timeout=90) as response, temporary_path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if temporary_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded artifact is empty: {path.name}")
        temporary_path.replace(path)
    except Exception as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download required model artifact {path.name}. "
            "Check that the upstream GitHub repository is still public."
        ) from exc


@asynccontextmanager
async def lifespan(app: FastAPI):
    for artifact_path, artifact_url in ARTIFACTS.items():
        ensure_artifact(artifact_path, artifact_url)

    ml_model["model"] = joblib.load(MODEL_PATH)
    ml_model["threshold"] = float(joblib.load(THRESHOLD_PATH))
    yield
    ml_model.clear()


app = FastAPI(
    title="Credit Risk Assessment API",
    description="Loan default risk prediction with an explainable assessment interface.",
    version="1.0.0",
    lifespan=lifespan,
)


class LoanApplication(BaseModel):
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in ml_model}


@app.post("/predict")
def predict(data: LoanApplication):
    if "model" not in ml_model:
        raise HTTPException(status_code=503, detail="Model is not ready yet.")

    input_df = pd.DataFrame([data.model_dump()])
    probability = float(ml_model["model"].predict_proba(input_df)[:, 1][0])
    prediction = int(probability >= ml_model["threshold"])

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": ml_model["threshold"],
        "Result": "High Risk" if prediction == 1 else "Low Risk",
    }


app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")
