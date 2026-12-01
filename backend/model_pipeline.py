
from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "manufacturing_dataset_1000_samples.csv"
MODEL_PATH = BASE_DIR / "model" / "manufacturing_pipeline.joblib"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
FEATURES_PATH = BASE_DIR / "reports" / "feature_importance.csv"
RANGES_PATH = BASE_DIR / "reports" / "operating_ranges.json"

TARGET = "Parts_Per_Hour"

# The 17 features specified in the capstone brief.
NUMERIC_FEATURES = [
    "Injection_Temperature",
    "Injection_Pressure",
    "Cycle_Time",
    "Cooling_Time",
    "Material_Viscosity",
    "Ambient_Temperature",
    "Machine_Age",
    "Operator_Experience",
    "Maintenance_Hours",
    "Temperature_Pressure_Ratio",
    "Total_Cycle_Time",
    "Efficiency_Score",
    "Machine_Utilization",
]

CATEGORICAL_FEATURES = [
    "Shift",
    "Machine_Type",
    "Material_Grade",
    "Day_of_Week",
]

# Time-derived features are added from Timestamp, as permitted by the project brief.
TIME_FEATURES = ["Hour", "Month"]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + TIME_FEATURES

EXPECTED_CATEGORIES = {
    "Shift": ["Day", "Evening", "Night"],
    "Machine_Type": ["Type_A", "Type_B", "Type_C"],
    "Material_Grade": ["Economy", "Standard", "Premium"],
    "Day_of_Week": [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"
    ],
}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = ["Timestamp", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return prepare_dataframe(df)


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df["Timestamp"], format="%d-%m-%Y %H:%M", errors="coerce")
    df["Hour"] = ts.dt.hour
    df["Month"] = ts.dt.month
    return df


def build_pipeline() -> Pipeline:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            categories=[EXPECTED_CATEGORIES[c] for c in CATEGORICAL_FEATURES],
            handle_unknown="ignore",
            drop="first",
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, NUMERIC_FEATURES + TIME_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def train_model(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    features_path: Path = FEATURES_PATH,
    ranges_path: Path = RANGES_PATH,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    df = load_dataset(data_path)

    X = df[ALL_MODEL_FEATURES].copy()
    y = df[TARGET].copy()

    # Split before fitting preprocessing to avoid test-data leakage.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    train_pred = pipeline.predict(X_train)
    test_pred = pipeline.predict(X_test)

    train_metrics = regression_metrics(y_train, train_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    # Staff brief also asks for classification metrics. These are calculated
    # only for a separate underperformance-detection task, not for regression.
    threshold = float(y_train.quantile(0.25))
    actual_under = (y_test < threshold).astype(int)
    predicted_under = (test_pred < threshold).astype(int)

    underperformance = {
        "threshold_parts_per_hour": threshold,
        "precision": float(precision_score(actual_under, predicted_under, zero_division=0)),
        "recall": float(recall_score(actual_under, predicted_under, zero_division=0)),
        "f1_score": float(f1_score(actual_under, predicted_under, zero_division=0)),
        "accuracy": float(accuracy_score(actual_under, predicted_under)),
        "definition": "Underperforming means Parts_Per_Hour is below the 25th percentile of training outputs.",
    }

    # Coefficients are available after preprocessing. Numerical features are
    # standardized, so their coefficients are comparable on the transformed scale.
    pre = pipeline.named_steps["preprocessor"]
    reg = pipeline.named_steps["regressor"]
    feature_names = pre.get_feature_names_out()
    coefficients = reg.coef_

    feature_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Absolute_Coefficient": np.abs(coefficients),
    }).sort_values("Absolute_Coefficient", ascending=False)
    feature_df.to_csv(features_path, index=False)

    # Monitoring ranges: IQR-based reference ranges from the training split.
    train_for_ranges = X_train.copy()
    ranges = {}
    for col in NUMERIC_FEATURES:
        q1 = float(train_for_ranges[col].quantile(0.25))
        q3 = float(train_for_ranges[col].quantile(0.75))
        ranges[col] = {
            "q1": q1,
            "q3": q3,
            "lower": q1,
            "upper": q3,
        }

    with open(ranges_path, "w", encoding="utf-8") as f:
        json.dump(ranges, f, indent=2)

    metrics = {
        "dataset": {
            "rows": int(len(df)),
            "original_columns": int(pd.read_csv(data_path).shape[1]),
            "model_features": int(len(ALL_MODEL_FEATURES)),
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "time_features": TIME_FEATURES,
            "target": TARGET,
        },
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "training": train_metrics,
        "testing": test_metrics,
        "underperformance": underperformance,
        "preprocessing": {
            "numeric_missing_values": "Median imputation fitted on training data",
            "numeric_scaling": "StandardScaler fitted on training data",
            "categorical_encoding": "OneHotEncoder(drop='first', handle_unknown='ignore')",
            "timestamp_processing": "Timestamp converted to Hour and Month",
        },
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    artifact = {
        "pipeline": pipeline,
        "threshold": threshold,
        "metrics": metrics,
        "feature_importance": feature_df.to_dict(orient="records"),
        "operating_ranges": ranges,
        "model_features": ALL_MODEL_FEATURES,
    }
    joblib.dump(artifact, model_path)

    return artifact


def load_artifact(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.exists():
        train_model()
    return joblib.load(model_path)


def prepare_prediction_input(data: dict[str, Any]) -> pd.DataFrame:
    row = pd.DataFrame([data])

    # Ensure time fields exist for API/UI predictions.
    if "Hour" not in row.columns:
        row["Hour"] = 12
    if "Month" not in row.columns:
        row["Month"] = 1

    return row[ALL_MODEL_FEATURES]


def predict_output(data: dict[str, Any], artifact: dict[str, Any] | None = None) -> float:
    artifact = artifact or load_artifact()
    X = prepare_prediction_input(data)
    return float(artifact["pipeline"].predict(X)[0])


def classify_underperformance(prediction: float, threshold: float) -> str:
    return "Underperforming" if prediction < threshold else "Normal / Good"


def recommendations_for_input(
    data: dict[str, Any],
    prediction: float,
    artifact: dict[str, Any] | None = None,
) -> list[str]:
    artifact = artifact or load_artifact()
    ranges = artifact["operating_ranges"]
    recs: list[str] = []

    for col in [
        "Injection_Temperature", "Injection_Pressure", "Cycle_Time",
        "Cooling_Time", "Material_Viscosity", "Ambient_Temperature",
        "Machine_Age", "Operator_Experience", "Maintenance_Hours",
        "Temperature_Pressure_Ratio", "Total_Cycle_Time",
        "Efficiency_Score", "Machine_Utilization",
    ]:
        value = data.get(col)
        if value is None or col not in ranges:
            continue
        low = ranges[col]["lower"]
        high = ranges[col]["upper"]
        if value < low:
            recs.append(f"{col}: current value is below the training-data IQR reference ({low:.2f}–{high:.2f}). Review the machine setting.")
        elif value > high:
            recs.append(f"{col}: current value is above the training-data IQR reference ({low:.2f}–{high:.2f}). Review the machine setting.")

    if not recs:
        recs.append("All monitored numerical parameters are inside their training-data IQR reference ranges.")

    if prediction < artifact["threshold"]:
        recs.insert(0, "Predicted output is below the underperformance threshold. Investigate cycle time, utilization, efficiency and maintenance conditions first.")

    return recs


def dataset_summary(data_path: Path = DATA_PATH) -> dict[str, Any]:
    raw = pd.read_csv(data_path)
    return {
        "rows": int(raw.shape[0]),
        "columns": int(raw.shape[1]),
        "missing_values": {k: int(v) for k, v in raw.isna().sum().items() if int(v) > 0},
        "target": {
            "mean": float(raw[TARGET].mean()),
            "median": float(raw[TARGET].median()),
            "min": float(raw[TARGET].min()),
            "max": float(raw[TARGET].max()),
        },
    }
