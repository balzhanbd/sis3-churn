import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# MLflow: connect to server and create experiment
mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("churn-prediction")
MODEL_NAME = "churn-model"

# 1. Load and clean data
df = pd.read_csv("data/churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = df.drop("customerID", axis=1)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

X = df.drop("Churn", axis=1)
y = df["Churn"]

num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessing
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 4. Models and their hyperparameters
models = {
    "LogisticRegression": (LogisticRegression,
        {"max_iter": 1000, "class_weight": "balanced"}),
    "RandomForest": (RandomForestClassifier,
        {"n_estimators": 200, "max_depth": 10, "class_weight": "balanced", "random_state": 42}),
    "GradientBoosting": (GradientBoostingClassifier,
        {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3, "random_state": 42}),
}

best = {"name": None, "f1": 0, "model_uri": None, "pipeline": None}

# 5. Train, evaluate and log every model
for name, (model_class, params) in models.items():
    with mlflow.start_run(run_name=name):                       # MLflow: one run per model
        pipeline = Pipeline([("preprocessor", preprocessor),
                             ("model", model_class(**params))])
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
        }

        # MLflow: parameters
        mlflow.log_param("model_type", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_params(params)

        # MLflow: metrics
        mlflow.log_metrics(metrics)

        # MLflow: saved model file as artifact
        joblib.dump(pipeline, "model.pkl")
        mlflow.log_artifact("model.pkl")

        # MLflow: model in MLflow format (needed for Registry)
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        print(f"{name}: F1 = {metrics['f1']:.3f}")

        if metrics["f1"] > best["f1"]:
            best = {"name": name, "f1": metrics["f1"],
                    "model_uri": model_info.model_uri, "pipeline": pipeline}

# 6. MLflow: register best model in Model Registry
registered = mlflow.register_model(best["model_uri"], MODEL_NAME)

client = MlflowClient()
client.set_registered_model_alias(MODEL_NAME, "champion", registered.version)
client.update_registered_model(
    MODEL_NAME, description="Customer churn classifier (Telco dataset)"
)

# keep local copy for API fallback
joblib.dump(best["pipeline"], "app/model.pkl")

print(f"\nBest: {best['name']} (F1 = {best['f1']:.3f})")
print(f"Registered as '{MODEL_NAME}' version {registered.version}, alias 'champion'")