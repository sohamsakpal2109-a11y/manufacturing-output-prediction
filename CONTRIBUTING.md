# Contributing

Thank you for helping improve the Manufacturing Equipment Output Prediction project.

## Development setup

1. Use Python 3.10 or 3.11.
2. Create and activate a virtual environment.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Keep the scikit-learn version at `1.7.2` unless you intentionally retrain and validate the serialized model artifact with a different version.

## Change guidelines

- Keep model, data-preparation, frontend, and API responsibilities separated.
- Preserve the expected feature names and ordering unless the training and inference paths are updated together.
- Do not introduce target leakage.
- Do not commit credentials, virtual environments, cache files, private datasets, or local editor settings.
- Update the README and architecture notes when application behavior or API contracts change.
- Do not describe IQR reference ranges as certified machine operating limits.

## Validation checklist

Before opening a pull request, where applicable:

```bash
python train.py
python generate_eda.py
```

Then check the Streamlit dashboard, prediction tab, EDA tab, monitoring tab, FastAPI `/health`, FastAPI `/docs`, and `POST /predict`.

## Pull requests

Include:

- A concise explanation of the change and its motivation.
- The relevant validation steps and their results.
- Updated documentation for changed features or request schemas.
- Real screenshots for user-interface changes, stored in `docs/screenshots/`.
