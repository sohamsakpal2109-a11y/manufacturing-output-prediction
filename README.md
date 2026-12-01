<div align="center">

# Manufacturing Equipment Output Prediction

### TNS India Foundation · AI/ML Capstone Project

**A supervised machine-learning application for estimating hourly manufacturing output, exploring production patterns, and flagging potentially underperforming operating configurations.**

!\[Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python\&logoColor=white)
!\[Scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn\&logoColor=white)
!\[Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit\&logoColor=white)
!\[FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi\&logoColor=white)
!\[Model](https://img.shields.io/badge/Model-Linear%20Regression-6A5ACD)
!\[Project](https://img.shields.io/badge/Project-AI%2FML%20Capstone-0B7285)

</div>

\---

## Table of Contents

* [Project Overview](#project-overview)
* [Problem Statement and Objectives](#problem-statement-and-objectives)
* [Key Capabilities](#key-capabilities)
* [Results at a Glance](#results-at-a-glance)
* [Application Preview and Visual Outputs](#application-preview-and-visual-outputs)
* [Execution Screenshots](#execution-screenshots)
* [System Architecture](#system-architecture)
* [End-to-End Workflow](#end-to-end-workflow)
* [Machine-Learning Methodology](#machine-learning-methodology)
* [Dataset and Feature Reference](#dataset-and-feature-reference)
* [Technology Stack](#technology-stack)
* [Repository Structure](#repository-structure)
* [Prerequisites](#prerequisites)
* [Local Installation and Execution](#local-installation-and-execution)
* [Model Training and EDA Generation](#model-training-and-eda-generation)
* [FastAPI Reference](#fastapi-reference)
* [Docker Deployment](#docker-deployment)
* [Screenshots: Where to Add Them](#screenshots-where-to-add-them)
* [Reports and Generated Artifacts](#reports-and-generated-artifacts)
* [Reproducibility and Model Compatibility](#reproducibility-and-model-compatibility)
* [Validation and Testing Notes](#validation-and-testing-notes)
* [Troubleshooting](#troubleshooting)
* [Security, Safety, and Data Handling](#security-safety-and-data-handling)
* [Limitations and Responsible Use](#limitations-and-responsible-use)
* [Future Improvements](#future-improvements)
* [Contributing](#contributing)
* [Publishing This Project on GitHub](#publishing-this-project-on-github)
* [Acknowledgements](#acknowledgements)
* [License](#license)

\---

## Project Overview

**Manufacturing Equipment Output Prediction** is a data-science capstone that applies supervised regression to estimate the number of parts a manufacturing process may produce per hour (`Parts\_Per\_Hour`). The estimate is based on machine, process, operator, material, shift, and time-context inputs.

The repository brings together four connected parts:

1. **Machine-learning pipeline:** a scikit-learn `Pipeline` that handles missing values, numerical scaling, categorical encoding, and Linear Regression.
2. **Interactive analytics application:** a Streamlit dashboard for reviewing dataset statistics, model metrics, production trends, predictions, EDA, and operating-range alerts.
3. **REST API:** a FastAPI service that exposes model predictions and supporting metadata through documented HTTP endpoints.
4. **Reproducible project assets:** the sample dataset, fitted model pipeline, EDA charts, evaluation metrics, feature-coefficient report, operating ranges, and Docker configuration.

The application is intended as an **analytics and decision-support prototype**. It does not connect to live factory equipment, control machinery, or guarantee production outcomes.

## Problem Statement and Objectives

Manufacturing output is influenced by multiple interacting factors. Reviewing each parameter independently makes it difficult to understand how a combination of process conditions may relate to hourly production.

The project aims to:

* Estimate hourly output from 17 capstone input features, with two additional features derived from the timestamp.
* Apply a consistent preprocessing and regression workflow.
* Evaluate prediction quality on a held-out test set.
* Separate continuous-output prediction from a secondary underperformance classification task.
* Explore numerical relationships, categorical production patterns, missing values, and feature coefficients.
* Compare an input configuration with interquartile-range (IQR) reference ranges learned from the training split.
* Expose the same prediction capability through both a browser-based interface and a REST API.

## Key Capabilities

|Area|Included functionality|
|-|-|
|Dataset overview|Record count, average/minimum/maximum output, missing-value summary|
|Model evaluation|R², MSE, RMSE, and MAE on the training and test splits|
|Interactive prediction|Input manufacturing parameters and estimate `Parts\_Per\_Hour`|
|Status classification|Label a prediction as `Underperforming` or `Normal / Good` using the training-derived threshold|
|Recommendations|Return review prompts for inputs outside training-data IQR reference ranges|
|EDA|Target distribution, correlation analysis, numerical scatter plots, and categorical comparisons|
|Feature analysis|Inspect transformed Linear Regression coefficients and coefficient magnitudes|
|REST API|Health, metrics, dataset summary, feature metadata, operating ranges, and prediction endpoints|
|Container execution|Build and run the Streamlit application and FastAPI service with Docker Compose|

## Results at a Glance

The figures below are the results recorded in the supplied `reports/metrics.json` and `reports/eda\_summary.json` files. They describe this dataset and this saved train/test split; they are not a guarantee of performance on a different factory, machine, or future dataset.

### Dataset snapshot

|Measure|Recorded value|
|-|-:|
|Dataset rows|1,000|
|Original dataset columns|19|
|Capstone input features|17|
|Timestamp-derived features|2 (`Hour`, `Month`)|
|Training records|800|
|Test records|200|
|Mean `Parts\_Per\_Hour`|29.2981|
|Median `Parts\_Per\_Hour`|28.2000|
|Minimum `Parts\_Per\_Hour`|5.0000|
|Maximum `Parts\_Per\_Hour`|68.6000|

### Regression performance

**Held-out test set**

|Metric|Value|Interpretation|
|-|-:|-|
|R²|**0.9060**|Proportion of target variance explained on the test split|
|MSE|**12.2641**|Mean squared prediction error|
|RMSE|**3.5020**|Typical error scale in the target's units, parts/hour|
|MAE|**2.7089**|Mean absolute prediction error, parts/hour|

### Underperformance-detection performance

The model's continuous prediction is also compared with a threshold of **17.70 parts/hour**, defined as the 25th percentile of the training target distribution.

|Metric|Value|
|-|-:|
|Precision|**96.77%**|
|Recall|**56.60%**|
|F1-score|**71.43%**|
|Accuracy|**88.00%**|

These classification metrics belong to the separate binary underperformance-detection task. They are **not** regression metrics. The high precision and lower recall mean that the detector is comparatively selective: some genuinely low-output test records are not flagged. The status should therefore be treated as a review signal, not as a safety alarm or an automatic decision.

## Application Preview and Visual Outputs

This section presents the application execution screens first, followed by the static exploratory-data-analysis (EDA) charts generated by the project. The four application screenshots are referenced directly from `docs/screenshots/`; commit the PNG files at the exact paths shown below and GitHub will render them automatically on the repository landing page.

### Execution Screenshots

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Dashboard</strong><br>
      <img src="docs/screenshots/Dashboard.png" alt="Manufacturing output prediction dashboard" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>EDA</strong><br>
      <img src="docs/screenshots/EDA.png" alt="Exploratory data analysis application screen" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Output Prediction</strong><br>
      <img src="docs/screenshots/Output.png" alt="Manufacturing output prediction result" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>Underperformance and Recommendation</strong><br>
      <img src="docs/screenshots/Underperformance%20and%20Recommendation.png" alt="Underperformance analysis and recommendations screen" width="100%">
    </td>
  </tr>
</table>

> \*\*Screenshot file requirement:\*\* place the four original PNG files in `docs/screenshots/` using the exact names shown above. The files must be committed to the same GitHub branch as this README for the images to appear.

### Core EDA outputs

<p align="center">
  <img src="docs/screenshots/01-target-distribution.png" alt="Distribution of hourly manufacturing output" width="48%" />
  <img src="docs/screenshots/02-correlation-heatmap.png" alt="Numerical feature correlation heatmap" width="48%" />
</p>

<p align="center">
  <img src="docs/screenshots/03-hourly-production-output.png" alt="Hourly production output over time" width="82%" />
</p>

### Numerical feature relationships

<p align="center">
  <img src="docs/screenshots/04-injection-temperature-vs-output.png" alt="Injection temperature versus parts per hour" width="48%" />
  <img src="docs/screenshots/05-injection-pressure-vs-output.png" alt="Injection pressure versus parts per hour" width="48%" />
</p>
<p align="center">
  <img src="docs/screenshots/06-cycle-time-vs-output.png" alt="Cycle time versus parts per hour" width="48%" />
  <img src="docs/screenshots/07-total-cycle-time-vs-output.png" alt="Total cycle time versus parts per hour" width="48%" />
</p>
<p align="center">
  <img src="docs/screenshots/08-efficiency-score-vs-output.png" alt="Efficiency score versus parts per hour" width="48%" />
  <img src="docs/screenshots/09-machine-utilization-vs-output.png" alt="Machine utilization versus parts per hour" width="48%" />
</p>

### Categorical production comparisons

<p align="center">
  <img src="docs/screenshots/10-output-by-shift.png" alt="Average output by shift" width="48%" />
  <img src="docs/screenshots/11-output-by-machine-type.png" alt="Average output by machine type" width="48%" />
</p>
<p align="center">
  <img src="docs/screenshots/12-output-by-material-grade.png" alt="Average output by material grade" width="48%" />
  <img src="docs/screenshots/13-output-by-day-of-week.png" alt="Average output by day of week" width="48%" />
</p>

## System Architecture

The project is organized around a shared model pipeline. The Streamlit frontend calls the pipeline directly in-process, while FastAPI exposes the same prediction logic over HTTP.

```mermaid
flowchart TB
    U\[Operator / Analyst]
    subgraph Interfaces\[Application Interfaces]
        S\[Streamlit UI\\nfrontend/app.py]
        A\[FastAPI REST API\\napi.py]
    end
    subgraph Core\[Shared ML Core]
        P\[backend/model\_pipeline.py]
        PRE\[Preprocessing Pipeline\\nImputation + Scaling + Encoding]
        LR\[Linear Regression]
        POST\[Prediction + Threshold + IQR Recommendations]
    end
    D\[(CSV Dataset\\ndata/)]
    M\[(Serialized Model Artifact\\nmodel/manufacturing\_pipeline.joblib)]
    R\[(Reports\\nmetrics / ranges / coefficients)]
    U --> S
    U --> A
    S --> P
    A --> P
    D --> P
    P --> PRE --> LR --> POST
    M --> POST
    POST --> S
    POST --> A
    P --> R
```

### Component responsibilities

|Component|Responsibility|
|-|-|
|`frontend/app.py`|Streamlit layout, parameter controls, dashboard tabs, Plotly charts, prediction display, monitoring view|
|`api.py`|FastAPI application, request validation with Pydantic, REST endpoint definitions|
|`backend/model\_pipeline.py`|Dataset loading, timestamp feature engineering, preprocessing pipeline, training, evaluation, artifact loading, prediction, thresholding, IQR recommendations|
|`backend/predict.py`|Thin prediction helper and backward-compatible legacy input adapter|
|`train.py`|Command-line entry point for training and saving the model artifact and reports|
|`generate\_eda.py` / `eda/generate\_eda.py`|Generate static EDA charts and `eda\_summary.json`|
|`data/`|Source CSV used for training and application analytics|
|`model/`|Serialized fitted scikit-learn pipeline and its metadata|
|`reports/`|Metrics, coefficient ranking, operating ranges, recommendations, and verification record|

A more detailed breakdown is available in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## End-to-End Workflow

```mermaid
flowchart TD
    A\[Load manufacturing CSV] --> B\[Validate required columns]
    B --> C\[Parse Timestamp]
    C --> D\[Derive Hour and Month]
    D --> E\[Select 17 capstone features + 2 time features]
    E --> F\[80/20 train-test split\\nrandom\_state=42]
    F --> G\[Fit preprocessing on training data only]
    G --> H\[Fit Linear Regression]
    H --> I\[Evaluate held-out test data]
    I --> J\[Calculate Q1 underperformance threshold]
    J --> K\[Save model + metrics + coefficients + IQR ranges]
    K --> L\[Streamlit and FastAPI load shared artifact]
    L --> M\[Prediction + status + recommendations]
```

At inference time, an input configuration is transformed by the fitted preprocessing steps, passed to Linear Regression, compared with the underperformance threshold, and evaluated against IQR reference ranges. The output is then shown in the Streamlit application or returned by the API.

## Machine-Learning Methodology

### Learning task

* **Learning type:** Supervised learning
* **Primary task:** Regression
* **Target:** `Parts\_Per\_Hour`
* **Estimator:** `sklearn.linear\_model.LinearRegression`
* **Split:** 80% training / 20% testing
* **Random state:** `42`

### Feature engineering

The source dataset includes a `Timestamp` column. It is parsed using the `%d-%m-%Y %H:%M` format and converted into two numeric model features:

* `Hour`: hour of day, 0–23
* `Month`: month of year, 1–12

The raw timestamp is not passed directly to Linear Regression.

### Preprocessing pipeline

|Feature group|Pipeline steps|
|-|-|
|Numerical|Median imputation → `StandardScaler`|
|Categorical|Most-frequent imputation → `OneHotEncoder(drop="first", handle\_unknown="ignore")`|

The numerical and categorical transformations are assembled with `ColumnTransformer`, then combined with Linear Regression in a single scikit-learn `Pipeline`.

**Leakage control:** The train/test split is performed before fitting the preprocessing pipeline. Imputation statistics, scaling parameters, and model coefficients are therefore learned from the training partition rather than from the full dataset.

### Target-leakage control

The project predicts `Parts\_Per\_Hour` and does not use target-derived output ratios or maintenance-per-part fields as predictors. This avoids feeding information derived from the answer back into the model.

### Evaluation approach

Regression quality is reported with R², MSE, RMSE, and MAE. A separate binary label is created for underperformance analysis:

* Actual underperformance: `y\_test < training\_target\_q25`
* Predicted underperformance: `y\_pred < training\_target\_q25`
* Threshold in the supplied run: `17.70 parts/hour`

Precision, recall, F1-score, and accuracy are evaluated only for this secondary binary task.

### Coefficient analysis

`reports/feature\_importance.csv` stores transformed feature names, signed Linear Regression coefficients, and absolute coefficient magnitudes. These values describe the fitted linear model; they are not causal effects. In particular, encoded categorical columns and standardized numerical columns have different representations, so coefficient magnitude should be interpreted with care.

## Dataset and Feature Reference

### Dataset profile

|Property|Value|
|-|-|
|File|`data/manufacturing\_dataset\_1000\_samples.csv`|
|Rows|1,000|
|Columns|19|
|Target|`Parts\_Per\_Hour`|
|Missing values|20 each in `Material\_Viscosity`, `Ambient\_Temperature`, and `Operator\_Experience`|

### Input features

**Numerical features (13):**

|Feature|Description|
|-|-|
|`Injection\_Temperature`|Injection process temperature|
|`Injection\_Pressure`|Injection process pressure|
|`Cycle\_Time`|Main machine cycle duration|
|`Cooling\_Time`|Cooling duration|
|`Material\_Viscosity`|Material viscosity measurement|
|`Ambient\_Temperature`|Ambient operating temperature|
|`Machine\_Age`|Age of the machine|
|`Operator\_Experience`|Operator experience measure|
|`Maintenance\_Hours`|Maintenance-hours measure|
|`Temperature\_Pressure\_Ratio`|Temperature-to-pressure ratio supplied in the dataset|
|`Total\_Cycle\_Time`|Combined cycle-time measure supplied in the dataset|
|`Efficiency\_Score`|Efficiency score|
|`Machine\_Utilization`|Machine utilization measure|

**Categorical features (4):**

|Feature|Expected categories|
|-|-|
|`Shift`|`Day`, `Evening`, `Night`|
|`Machine\_Type`|`Type\_A`, `Type\_B`, `Type\_C`|
|`Material\_Grade`|`Economy`, `Standard`, `Premium`|
|`Day\_of\_Week`|Monday through Sunday|

**Timestamp-derived features (2):** `Hour` and `Month` are engineered when the training dataset is loaded. They are accepted by the API as optional fields with defaults of 12 and 1, respectively.

**Prediction target:** `Parts\_Per\_Hour`, the hourly output value the regression model estimates.

> The README intentionally describes feature meanings at the level supported by the dataset and implementation. Confirm physical units and shop-floor definitions against the original data specification before using the fields operationally.

## Technology Stack

|Layer|Technology|Usage|
|-|-|-|
|Language|Python 3.10+|Application and ML implementation|
|Data processing|pandas, NumPy|Dataset loading, cleaning, feature preparation|
|Machine learning|scikit-learn 1.7.2|Preprocessing, Linear Regression, evaluation|
|Model persistence|joblib|Save and load the fitted pipeline and metadata|
|Interactive UI|Streamlit|Dashboard, input controls, analytics tabs|
|Visualization|Plotly, Matplotlib, Seaborn|Interactive and static charts|
|API|FastAPI, Pydantic, Uvicorn|REST endpoints and request validation|
|Containerization|Docker, Docker Compose|Reproducible local container execution|

## Repository Structure

```text
TNS-Manufacturing-Output-Prediction/
│
├── README.md
├── CONTRIBUTING.md
├── .gitignore
├── .dockerignore
├── .gitattributes
├── requirements.txt
├── train.py
├── api.py
├── generate\_eda.py
├── Dockerfile
├── docker-compose.yml
│
├── .streamlit/
│   └── config.toml
│
├── backend/
│   ├── \_\_init\_\_.py
│   ├── model\_pipeline.py
│   └── predict.py
│
├── frontend/
│   └── app.py
│
├── data/
│   └── manufacturing\_dataset\_1000\_samples.csv
│
├── model/
│   └── manufacturing\_pipeline.joblib
│
├── eda/
│   ├── generate\_eda.py
│   ├── eda\_summary.json
│   └── 13 generated EDA charts
│
├── reports/
│   ├── metrics.json
│   ├── model\_evaluation\_report.md
│   ├── feature\_importance.csv
│   ├── operating\_ranges.json
│   ├── recommendations.md
│   └── verification.json
│
└── docs/
    ├── ARCHITECTURE.md
    └── screenshots/
        ├── Dashboard.png
        ├── EDA.png
        ├── Output.png
        ├── Underperformance and Recommendation.png
        └── 13 EDA chart images
```

The local Python environment (`.venv/`), bytecode caches, and unused legacy pickle/scaler files are deliberately not part of the repository package.

## Prerequisites

Choose one of the following execution paths.

### Local Python execution

* Python **3.10 or 3.11** recommended.
* `pip` package installer.
* Git, if you plan to publish or version-control the project.

### Docker execution

* Docker Desktop or Docker Engine.
* Docker Compose v2 (`docker compose`).

The supplied Dockerfile uses `python:3.11-slim`.

## Local Installation and Execution

The following commands are written for Windows PowerShell. Commands for macOS/Linux are included where activation differs.

### 1\. Extract and open the project folder

Extract `TNS-Manufacturing-Output-Prediction-GitHub.zip`. Open a terminal in the extracted `TNS-Manufacturing-Output-Prediction` directory, the directory containing `requirements.txt` and `train.py`.

### 2\. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
```

**Windows Command Prompt:**

```bat
py -3.10 -m venv .venv
.venv\\Scripts\\activate.bat
```

**macOS/Linux:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks activation for the current terminal session, use:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

### 3\. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The scikit-learn version is deliberately pinned to match the committed joblib artifact. See [Reproducibility and Model Compatibility](#reproducibility-and-model-compatibility).

### 4\. Train or refresh the model

```bash
python train.py
```

The command trains the pipeline and refreshes:

* `model/manufacturing\_pipeline.joblib`
* `reports/metrics.json`
* `reports/feature\_importance.csv`
* `reports/operating\_ranges.json`

The terminal prints the train/test metrics and underperformance metrics.

### 5\. Launch the Streamlit application

```bash
streamlit run frontend/app.py
```

Open the local address printed by Streamlit. The default is:

```text
http://localhost:8501
```

The Streamlit application includes four main tabs:

1. **Dashboard:** dataset overview, model test metrics, underperformance metrics, and production trend.
2. **Predict Output:** current input configuration, predicted parts/hour, status, gauge, and recommendations.
3. **EDA \& Feature Analysis:** missing values, correlations, heatmap, numerical relationships, categorical comparisons, and model coefficients.
4. **Underperformance \& Recommendations:** threshold-based status, IQR reference-range checks, and review recommendations.

### 6\. Launch the API in a second terminal

Keep the virtual environment active, open a second terminal in the project root, activate `.venv`, and run:

```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

API base URL:

```text
http://127.0.0.1:8000
```

Interactive Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

Alternative ReDoc documentation:

```text
http://127.0.0.1:8000/redoc
```

## Model Training and EDA Generation

### Rebuild the static EDA charts

From the project root:

```bash
python generate\_eda.py
```

The script reads `data/manufacturing\_dataset\_1000\_samples.csv` and writes chart files plus `eda/eda\_summary.json` into `eda/`.

The original EDA generation produces:

* Target distribution
* Numerical correlation heatmap
* Hourly output over time
* Injection temperature versus output
* Injection pressure versus output
* Cycle time versus output
* Total cycle time versus output
* Efficiency score versus output
* Machine utilization versus output
* Output by shift
* Output by machine type
* Output by material grade
* Output by day of week

The copies in `docs/screenshots/` are the visual assets embedded in this README. If you regenerate the EDA charts and want the README gallery to reflect the new run, replace the corresponding images in `docs/screenshots/` as well.

## FastAPI Reference

### Available endpoints

|Method|Endpoint|Description|
|-|-|-|
|`GET`|`/`|Basic application and model status information|
|`GET`|`/health`|Health response and whether the model artifact loaded|
|`GET`|`/metrics`|Stored training, testing, and underperformance metrics|
|`GET`|`/dataset-summary`|Dataset dimensions, missing values, and target summary|
|`GET`|`/feature-importance`|Transformed Linear Regression coefficients|
|`GET`|`/operating-ranges`|Training-data IQR reference ranges|
|`POST`|`/predict`|Predict output, assign status, and return recommendations|

### Example prediction request

Open `http://127.0.0.1:8000/docs`, expand `POST /predict`, choose **Try it out**, and submit a body such as:

```json
{
  "Injection\_Temperature": 215.0,
  "Injection\_Pressure": 116.0,
  "Cycle\_Time": 35.0,
  "Cooling\_Time": 12.0,
  "Material\_Viscosity": 250.0,
  "Ambient\_Temperature": 23.0,
  "Machine\_Age": 7.0,
  "Operator\_Experience": 30.0,
  "Maintenance\_Hours": 50.0,
  "Shift": "Day",
  "Machine\_Type": "Type\_A",
  "Material\_Grade": "Standard",
  "Day\_of\_Week": "Monday",
  "Temperature\_Pressure\_Ratio": 1.88,
  "Total\_Cycle\_Time": 47.0,
  "Efficiency\_Score": 0.20,
  "Machine\_Utilization": 0.35,
  "Hour": 12,
  "Month": 1
}
```

`Material\_Viscosity`, `Ambient\_Temperature`, and `Operator\_Experience` are optional in the Pydantic request model and can be omitted or sent as `null`; the fitted numerical imputer handles missing values. `Hour` and `Month` are optional and default to 12 and 1.

### Example response shape

```json
{
  "predicted\_parts\_per\_hour": 0.0,
  "status": "Normal / Good",
  "underperformance\_threshold": 17.7,
  "recommendations": \[
    "All monitored numerical parameters are inside their training-data IQR reference ranges."
  ]
}
```

The numeric prediction above is a schema illustration, not a claimed result for the example request. The actual response is computed by the model loaded in your environment.

### Example `curl.exe` request

```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{"Injection\_Temperature":215,"Injection\_Pressure":116,"Cycle\_Time":35,"Cooling\_Time":12,"Machine\_Age":7,"Maintenance\_Hours":50,"Shift":"Day","Machine\_Type":"Type\_A","Material\_Grade":"Standard","Day\_of\_Week":"Monday","Temperature\_Pressure\_Ratio":1.88,"Total\_Cycle\_Time":47,"Efficiency\_Score":0.2,"Machine\_Utilization":0.35,"Material\_Viscosity":250,"Ambient\_Temperature":23,"Operator\_Experience":30,"Hour":12,"Month":1}'
```

## Docker Deployment

Docker Compose starts the Streamlit UI and FastAPI service in the same application container, exposing both ports.

### Build and start

```bash
docker compose up --build
```

Open:

|Service|URL|
|-|-|
|Streamlit UI|`http://localhost:8501`|
|FastAPI|`http://localhost:8000`|
|Swagger UI|`http://localhost:8000/docs`|

Stop the containers:

```bash
docker compose down
```

The Dockerfile installs `requirements.txt`, copies the project, retrains the model, regenerates EDA outputs, and starts Uvicorn and Streamlit. The `.dockerignore` file excludes local virtual environments, caches, secrets, and editor metadata from the build context.

## Screenshots: Where to Add Them

All screenshot paths in this README are relative to the repository root. Store the four application-execution PNGs in **`docs/screenshots/`**, alongside the 13 existing EDA chart images. Do not put them in the project root or in `eda/`.

### Required application screenshots

|Display name|Exact PNG filename|Full repository path|What it should show|
|-|-|-|-|
|Dashboard|`Dashboard.png`|`docs/screenshots/Dashboard.png`|Main dashboard, KPI cards, dataset/model overview, and production trend|
|EDA|`EDA.png`|`docs/screenshots/EDA.png`|EDA interface with the charts, distributions, or feature analysis visible|
|Output|`Output.png`|`docs/screenshots/Output.png`|A completed output-prediction run, including the predicted parts/hour value and status|
|Underperformance and Recommendation|`Underperformance and Recommendation.png`|`docs/screenshots/Underperformance and Recommendation.png`|Underperformance status, operating-range checks, and recommendation messages|

**Important:** keep the filenames and capitalization exactly as shown. The final filename contains spaces; the README image reference URL-encodes those spaces as `%20`, which GitHub resolves to the original filename.

### Add the screenshots on Windows

1. Open the extracted project folder.
2. Open `docs`, then open `screenshots`.
3. Copy the four PNG files into that `screenshots` folder.
4. Confirm the folder contains these four files in addition to the existing EDA chart images:

```text
    docs/
    └── screenshots/
        ├── Dashboard.png
        ├── EDA.png
        ├── Output.png
        ├── Underperformance and Recommendation.png
        ├── 01-target-distribution.png
        ├── 02-correlation-heatmap.png
        └── ...remaining EDA chart images
```

### Commit the screenshots to GitHub

Run these commands from the repository root after copying the images:

```powershell
git add README.md docs/screenshots/
git status
git commit -m "Add application execution screenshots to README"
git push
```

Refresh the repository homepage. The four execution screenshots will appear in the **Application Preview and Visual Outputs** section near the top of the README. GitHub renders images only when the PNG files themselves are present in the repository; adding image references to Markdown alone does not upload the image files.

**Image quality and privacy:** use the genuine application screenshots, save them as PNG, keep text readable, and crop unrelated desktop content. Hide passwords, tokens, personal information, private data, and sensitive local paths before committing.

## Reports and Generated Artifacts

|Path|Contents|
|-|-|
|`model/manufacturing\_pipeline.joblib`|Serialized fitted preprocessing + Linear Regression pipeline and metadata|
|`reports/metrics.json`|Dataset shape, split configuration, regression metrics, underperformance metrics, preprocessing notes|
|`reports/feature\_importance.csv`|Signed and absolute transformed feature coefficients|
|`reports/operating\_ranges.json`|Q1/Q3 IQR reference range for each monitored numeric feature|
|`reports/model\_evaluation\_report.md`|Human-readable evaluation report|
|`reports/recommendations.md`|Decision-support recommendations and operational caution|
|`reports/verification.json`|Verification record supplied with the source project|
|`eda/eda\_summary.json`|Dataset dimensions, missing values, target summary, and target correlations|
|`eda/\*.png`|Static EDA chart outputs|
|`docs/screenshots/\*.png`|Four application execution screenshots plus the README EDA chart gallery|

## Reproducibility and Model Compatibility

The model file is a serialized scikit-learn object. The supplied environment metadata identifies **scikit-learn 1.7.2** as the version used to create `model/manufacturing\_pipeline.joblib`. For that reason, the GitHub package pins:

```text
scikit-learn==1.7.2
```

Do not casually remove this pin or upgrade scikit-learn while continuing to load the existing joblib artifact. Scikit-learn does not guarantee cross-version compatibility for persisted estimators. If you intentionally change the scikit-learn version:

1. Create or update the environment with the new version.
2. Run `python train.py` to retrain and rewrite the artifact in that environment.
3. Run a prediction smoke test and regenerate the reports.
4. Commit the new artifact and dependency pin together.

The train/test split uses `random\_state=42`, making the split deterministic for the same dataset and compatible package behavior. Reproducibility may still vary if the dataset or dependency versions change.

## Validation and Testing Notes

The supplied `reports/verification.json` records successful training, EDA generation, Python compilation, FastAPI import, and a prediction smoke test for the project environment from which the archive was created. The source files were also syntax-compiled during preparation of this GitHub package.

A cross-version smoke test using scikit-learn 1.8.0 against the supplied 1.7.2 artifact produced an incompatibility error. This is why the final package pins scikit-learn to 1.7.2. Re-run the following checks after installing the pinned dependencies:

```bash
python train.py
python generate\_eda.py
```

Then verify manually:

* Streamlit opens at port 8501.
* The Dashboard tab renders dataset and model metrics.
* Predict Output returns a numeric prediction and status.
* EDA charts and tables render.
* Monitoring shows IQR checks and recommendations.
* FastAPI `/health` reports `model\_loaded: true`.
* FastAPI `/docs` loads and `POST /predict` returns the response structure shown above.

There is no separate automated `pytest` suite in the supplied project snapshot.

## Troubleshooting

|Symptom|Likely cause|Resolution|
|-|-|-|
|`ModuleNotFoundError`|Virtual environment not activated or dependencies not installed|Activate `.venv` and run `python -m pip install -r requirements.txt`|
|Model load error involving scikit-learn internals|Artifact and installed scikit-learn versions differ|Install the pinned `scikit-learn==1.7.2`; if upgrading intentionally, retrain the model in that environment|
|`FileNotFoundError` for the CSV|Command executed outside the project root or dataset moved|Run commands from the directory containing `train.py` and confirm the `data/` folder exists|
|Port 8501 or 8000 already in use|Another process is bound to the port|Stop the other process or choose another port when launching the service|
|API returns `model\_loaded: false` or cannot load model|Missing/corrupt artifact or dependency mismatch|Run `python train.py`, verify the model file, and check the pinned package versions|
|EDA generation cannot find columns|Dataset schema does not match the expected capstone fields|Restore the supplied CSV or update feature validation and EDA logic consistently|
|Docker build fails during dependency installation|Network/package index issue or unsupported Python/dependency combination|Retry with network access and retain the Python 3.11 base image and version pin|
|README images do not render on GitHub|Image moved, filename case changed, or path is incorrect|Keep exact image names under `docs/screenshots/` and use repository-relative paths|

## Security, Safety, and Data Handling

* Never commit `.env` files, API keys, access tokens, cloud credentials, private keys, or `.streamlit/secrets.toml`.
* The supplied project does not require credentials for local execution.
* Do not add production manufacturing datasets unless you have permission to publish them and have removed confidential or identifying information.
* Treat joblib/pickle files as trusted executable artifacts. Do not load a model file from an untrusted source.
* The API has no authentication or authorization layer in this snapshot. Do not expose it publicly or to an untrusted network without adding appropriate access control, TLS termination, rate limiting, validation, and operational monitoring.
* The app is an analytical prototype; do not connect its outputs directly to machine actuators or safety-critical control loops.

## Limitations and Responsible Use

1. **Dataset scope:** the supplied dataset has 1,000 rows. It may not represent all machines, materials, production lines, operators, plants, or seasonal conditions.
2. **Model scope:** Linear Regression models a linear relationship in the transformed feature space. It may not capture complex nonlinear interactions.
3. **External validity:** the test-set metrics apply only to the supplied split. Performance can change substantially on new production data.
4. **Underperformance recall:** the recorded recall is 56.60%, so the threshold classifier misses some low-output examples. It must not be the only monitoring control.
5. **IQR checks:** the reference ranges are descriptive ranges learned from the training data, not engineered operating limits or manufacturer-approved safety limits.
6. **Recommendations:** the messages are review prompts, not guaranteed optimal settings. Any operational change requires validation by qualified manufacturing and safety personnel.
7. **Deployment:** no authentication, user management, live sensor ingestion, streaming pipeline, database, or cloud deployment configuration is included.

## Future Improvements

Possible next steps for a subsequent project version include:

* Add automated unit and integration tests for preprocessing, training, API validation, and prediction.
* Add a time-aware evaluation strategy if timestamp ordering and forecasting are central to the use case.
* Benchmark regularized linear models and nonlinear regressors against the current baseline.
* Add residual analysis, prediction intervals, and drift monitoring.
* Version the dataset and model artifact with a data/model registry.
* Add authentication, authorization, audit logs, and API rate limits before any shared deployment.
* Build a streaming ingestion layer only when actual sensor interfaces and data-governance requirements are defined.

These are recommendations for future development, not features currently implemented.

## Contributing

Contributions should preserve the separation between data preparation, model training, application presentation, and API behavior.

1. Create a feature branch from `main`.
2. Keep changes focused and update documentation when behavior or inputs change.
3. Do not commit local environments, secrets, generated caches, or private datasets.
4. Run `python train.py` and `python generate\_eda.py` when changes affect the model or EDA pipeline.
5. Verify both Streamlit and FastAPI locally where relevant.
6. Open a pull request with a concise summary, rationale, validation steps, and screenshots for user-facing changes.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the repository contribution checklist.

## Publishing This Project on GitHub

The final ZIP is already structured as a repository-ready folder. Extract it, create an empty GitHub repository, and push the folder contents.

### 1\. Create a new repository

1. Sign in to [GitHub](https://github.com/).
2. Select **New repository** from the `+` menu.
3. Use a repository name such as `manufacturing-output-prediction`.
4. Add a short description, for example: `Manufacturing equipment output prediction using Linear Regression, Streamlit, and FastAPI.`
5. Choose **Public** or **Private** based on your intended visibility.
6. Do **not** initialize the remote repository with a README, `.gitignore`, or license. This package already contains its README and Git ignore rules.
7. Select **Create repository** and keep the page open to copy the repository URL.

### 2\. Open the extracted project folder

In File Explorer, open `TNS-Manufacturing-Output-Prediction`. Confirm that `README.md`, `requirements.txt`, `train.py`, `api.py`, and the `backend/`, `frontend/`, `data/`, `model/`, `reports/`, and `docs/` directories are directly inside this folder.

Open PowerShell in this exact folder. Do not initialize Git in its parent directory.

### 3\. Initialize Git and inspect the files

```powershell
git init
git branch -M main
git status --short
git add .
git status --short
```

Review the staged file list. It should include source code, dataset, reports, model artifact, EDA charts, and README screenshot assets. It should **not** include `.venv/`, `\_\_pycache\_\_/`, `.env`, secrets, or local editor folders.

### 4\. Create the first commit

```powershell
git commit -m "Initial commit: manufacturing output prediction"
```

If Git asks for an identity, configure the name and email you use for GitHub:

```powershell
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Then repeat the commit command.

### 5\. Connect the GitHub repository

Replace `YOUR\_USERNAME` with your GitHub username and use the URL shown on your newly created repository page:

```powershell
git remote add origin https://github.com/YOUR\_USERNAME/manufacturing-output-prediction.git
git remote -v
```

### 6\. Push the project

```powershell
git push -u origin main
```

Complete GitHub's browser authentication or credential-manager prompt if one appears. GitHub account passwords are not used as Git HTTPS passwords; use the supported browser sign-in, Git Credential Manager, GitHub CLI, or a Personal Access Token when required.

### 7\. Verify the repository

Refresh the repository page. Confirm that:

* The README appears on the repository home page.
* The four application screenshots and EDA charts load from `docs/screenshots/`.
* The project folders are visible.
* No `.venv`, secrets, or cache files were uploaded.
* The `requirements.txt` pin is visible and the model file is present.

### 8\. Add repository topics

Suggested GitHub topics:

`machine-learning` · `regression` · `manufacturing-analytics` · `streamlit` · `fastapi` · `scikit-learn` · `python` · `data-science`

### 9\. Push future changes

After editing files:

```powershell
git status
git add .
git commit -m "Describe the change"
git push
```

For a new feature, create a separate branch and open a pull request rather than committing experimental work directly to `main`.

## Acknowledgements

This repository preserves the supplied **TNS India Foundation AI/ML Capstone Project** implementation and its manufacturing-output prediction workflow. The original dataset, model pipeline, reports, EDA outputs, Streamlit frontend, FastAPI backend, and Docker files were retained unless they were local-only, generated cache, secret-like, or unused legacy artifacts.

## License

No license file was present in the supplied source archive, so this package does not claim an open-source license. Before making the repository public for reuse, choose and add a license only if you have the rights and authorization to do so. Until a license is added, do not assume others have permission to reuse or redistribute the code or data.

