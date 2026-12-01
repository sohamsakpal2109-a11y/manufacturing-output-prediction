# Model Evaluation Report

## Dataset
- Records: 1000
- Target: Parts_Per_Hour
- Required capstone features used: 17
- Additional derived timestamp features: Hour, Month
- Train/test split: 80/20, random_state=42

## Preprocessing
- Numerical missing values: median imputation fitted on training data
- Numerical scaling: StandardScaler fitted on training data
- Categorical encoding: OneHotEncoder with drop=first and handle_unknown=ignore
- Timestamp: converted to Hour and Month
- Target-derived predictors were not used, avoiding target leakage

## Regression metrics
- R2: 0.906017
- MSE: 12.264087
- RMSE: 3.502012
- MAE: 2.708894

## Underperformance classification metrics
- threshold_parts_per_hour: 17.700000
- precision: 0.967742
- recall: 0.566038
- f1_score: 0.714286
- accuracy: 0.880000

### Definition
Underperforming means Parts_Per_Hour is below the 25th percentile of training outputs.

## Interpretation
The primary task is regression, so R², MSE, RMSE and MAE evaluate output prediction. Precision, recall, F1-score and accuracy are reported only for the separate binary underperformance-detection task.
