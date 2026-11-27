# Customer Churn Prediction — ML System (SIS 3)

End-to-end ML system built as a continuation of Practical Task 6:
model training with **MLflow experiment tracking**, **MLflow Model Registry**,
**FastAPI** prediction service, **Streamlit** frontend, all running with **Docker Compose**.

## Dataset
**Telco Customer Churn** (Kaggle, blastchar)
- 7032 customers after cleaning (11 rows with missing `TotalCharges` removed)
- 19 features: 4 numerical + 15 categorical
- Target: `Churn` — 26.5% Yes / 73.5% No (imbalanced → main metric is **F1**)

## Models
Each model is an sklearn `Pipeline`: `ColumnTransformer` (StandardScaler + OneHotEncoder) → classifier.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.726 | 0.490 | 0.797 | 0.607 | 0.835 |
| **Random Forest** | 0.742 | 0.510 | 0.767 | **0.613** | 0.830 |
| Gradient Boosting | 0.781 | 0.604 | 0.513 | 0.555 | 0.833 |

Best model (by F1): **Random Forest** → registered in MLflow Model Registry as
`churn-model`, **version 1**, alias **`@champion`**.

## MLflow
- **Experiment:** `churn-prediction` — one run per model
- **Logged parameters:** model type, test size, hyperparameters (`n_estimators`, `max_depth`, `class_weight`, `learning_rate`, ...)
- **Logged metrics:** accuracy, precision, recall, F1, ROC-AUC
- **Logged artifacts:** `model.pkl` + MLflow model with input signature
- **Model Registry:** best model registered as `churn-model` with alias `champion`;
  the API loads `models:/churn-model@champion` (falls back to local `app/model.pkl` if MLflow is unavailable)

## Architecture
```
User → Streamlit (8501) → FastAPI (8000) → MLflow Registry (5001) → churn-model@champion
```

| Service | Description | URL |
|---|---|---|
| `mlflow` | Tracking server + Model Registry | http://localhost:5001 |
| `api` | FastAPI prediction service | http://localhost:8000/docs |
| `frontend` | Streamlit user interface | http://localhost:8501 |

## How to run
```bash
# 1. Start MLflow server
docker compose up -d mlflow

# 2. Train models, log them to MLflow and register the best one
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train.py

# 3. Start the whole system
docker compose up --build
```

To stop: `docker compose down`

## Project structure
```
sis3-churn/
├── data/churn.csv                # dataset
├── notebooks/eda.ipynb           # exploratory data analysis
├── train.py                      # training + MLflow tracking + registry
├── app/
│   ├── main.py                   # FastAPI service
│   └── model.pkl                 # fallback model
├── frontend/streamlit_app.py     # Streamlit UI
├── Dockerfile                    # image for API and MLflow
├── Dockerfile.streamlit          # image for frontend
├── docker-compose.yml            # all services
├── requirements.txt              # full dev environment
├── requirements-api.txt          # API dependencies
├── requirements-frontend.txt     # frontend dependencies
└── screenshots/                  # screenshots for the report
```

## Screenshots

### FastAPI (Swagger)
![Swagger](screenshots/01_swagger.png)

### MLflow — Experiment Tracking
Comparison of 3 runs (Parallel Coordinates Plot, F1):
![Compare runs](screenshots/02_mlflow_compare.png)

Random Forest run — logged metrics and parameters:
![Run metrics and parameters](screenshots/03_mlflow_run_metrics.png)

Logged artifact — saved model file:
![Artifacts](screenshots/04_mlflow_artifacts.png)

### MLflow — Model Registry
Registered model `churn-model`, version 1, alias `@champion`:
![Model Registry](screenshots/05_model_registry.png)

API loads the model from the Registry:
![API loads model from Registry](screenshots/06_api_model_source.png)

### Streamlit Frontend
High-risk customer (Month-to-month, tenure 12):
![High risk](screenshots/07_streamlit_high_risk.png)

Low-risk customer (Two year, tenure 60):
![Low risk](screenshots/08_streamlit_low_risk.png)

### Docker Compose
All 3 services running:
![docker compose ps](screenshots/09_docker_compose_ps.png)