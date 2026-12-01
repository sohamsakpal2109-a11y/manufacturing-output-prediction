# Architecture Notes

## Purpose

This note describes the implementation boundaries and runtime flow of the Manufacturing Equipment Output Prediction capstone. It supplements the root README; the source code remains the implementation authority.

## Logical architecture

```mermaid
flowchart TB
    subgraph Input[Input and Data]
      CSV[(manufacturing_dataset_1000_samples.csv)]
      PARAMS[Operator-entered process and machine parameters]
    end
    subgraph Training[Offline training]
      LOADER[load_dataset / prepare_dataframe]
      SPLIT[80/20 train_test_split]
      TRANSFORM[ColumnTransformer\nNumeric: median + StandardScaler\nCategorical: mode + OneHotEncoder]
      REG[LinearRegression]
      REPORTS[Metrics / coefficients / IQR ranges]
      ARTIFACT[(manufacturing_pipeline.joblib)]
      CSV --> LOADER --> SPLIT --> TRANSFORM --> REG
      REG --> REPORTS
      REG --> ARTIFACT
    end
    subgraph Runtime[Application runtime]
      UI[Streamlit frontend]
      API[FastAPI REST layer]
      CORE[Shared backend prediction functions]
      ARTIFACT --> CORE
      PARAMS --> UI
      PARAMS --> API
      UI --> CORE
      API --> CORE
      CORE --> OUT[Prediction / status / recommendations]
      OUT --> UI
      OUT --> API
    end
```

## Training boundary

`backend/model_pipeline.py` is the central module. It owns:

- Required-column validation and CSV loading.
- Parsing of `Timestamp` and derivation of `Hour` and `Month`.
- The fixed feature lists and known categorical levels.
- The numerical and categorical preprocessing sub-pipelines.
- The train/test split and Linear Regression fit.
- Regression and secondary underperformance metrics.
- Coefficient extraction and IQR reference-range generation.
- Serialization of the complete pipeline and accompanying metadata.

The split is created before `Pipeline.fit`, so preprocessing statistics are learned from the training partition only.

## Inference boundary

The serialized artifact stores the trained preprocessing/regression pipeline, the underperformance threshold, metrics, coefficients, operating ranges, and model feature names. At runtime, the input is arranged into the expected feature order and the fitted pipeline returns one continuous `Parts_Per_Hour` estimate.

The estimate is then:

1. Compared with the training-derived 25th-percentile threshold.
2. Labelled `Underperforming` or `Normal / Good`.
3. Compared with IQR reference ranges for monitored numerical parameters.
4. Returned with review recommendations.

## Interface boundary

- `frontend/app.py` imports and calls backend functions directly. It is not required to call the local REST API to make predictions.
- `api.py` exposes the same model functions as HTTP endpoints and validates the request using a Pydantic model.
- Both interfaces depend on the same trained artifact and data/report paths under the repository root.

## Persistence

| Asset | Location | Role |
|---|---|---|
| Source dataset | `data/` | Training and dashboard data source |
| Model artifact | `model/manufacturing_pipeline.joblib` | Fitted estimator and metadata |
| Evaluation metrics | `reports/metrics.json` | Train/test and auxiliary classification evaluation |
| Feature coefficients | `reports/feature_importance.csv` | Transformed regression coefficient output |
| Reference ranges | `reports/operating_ranges.json` | Training-split IQR bounds for monitoring |
| EDA summary | `eda/eda_summary.json` | Dataset-level descriptive statistics |

## Runtime ports

| Service | Default port | Local address |
|---|---:|---|
| Streamlit | 8501 | `http://localhost:8501` |
| FastAPI | 8000 | `http://localhost:8000` |

## Operational boundary

The current project is a local capstone prototype. It has no live sensor ingestion, production database, authentication, authorization, audit logging, model-serving gateway, or machine-control integration. Any such capability requires a separately designed and security-reviewed extension.
