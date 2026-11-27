import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_NAME = "churn-model"
MODEL_ALIAS = "champion"
LOCAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")


def load_model():
    """Load model from MLflow Registry; fall back to local file if MLflow is unavailable."""
    if TRACKING_URI:
        try:
            mlflow.set_tracking_uri(TRACKING_URI)
            uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
            m = mlflow.sklearn.load_model(uri)
            print(f"Model loaded from MLflow Registry: {uri}")
            return m, f"MLflow Registry ({uri})"
        except Exception as e:
            print(f"Could not load model from MLflow: {e}. Using local file.")
    return joblib.load(LOCAL_MODEL_PATH), "local file (app/model.pkl)"


model, MODEL_SOURCE = load_model()

app = FastAPI(title="Customer Churn Prediction API")


class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    }


@app.get("/")
def root():
    return {"status": "ok", "model_source": MODEL_SOURCE}


@app.post("/predict")
def predict(customer: Customer):
    df = pd.DataFrame([customer.model_dump()])
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])
    return {
        "churn": "Yes" if prediction == 1 else "No",
        "churn_probability": round(probability, 3),
    }