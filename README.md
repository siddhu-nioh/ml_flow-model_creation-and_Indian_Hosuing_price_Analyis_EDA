
# Real Estate Investment Advisor - Project scaffold

## Structure
- src/ : Python modules for cleaning, feature engineering, training, and prediction
- app/ : Streamlit demo app that loads saved models
- models/ : output location for joblib model artifacts
- requirements.txt : Python dependencies
- Dockerfile : simple container for serving Streamlit app

## Quick start (local)
1. Place the original CSV at `data/india_housing_prices.csv`.
2. Clean data:
   ```bash
   python -m src.data_cleaning --input data/india_housing_prices.csv --output data/india_housing_prices_cleaned.csv
   ```
3. Create features and targets (example using Python REPL or import src.features):
   ```python
   from src.features import create_features, create_targets
   import pandas as pd
   df = pd.read_csv('data/india_housing_prices_cleaned.csv')
   df = create_features(df)
   df = create_targets(df)
   df.to_csv('data/india_housing_prices_cleaned_with_targets.csv', index=False)
   ```
4. Train models and log to MLflow (file-based):
   ```bash
   python -m src.train --input data/india_housing_prices_cleaned_with_targets.csv --models_dir models --mlflow_uri file:/tmp/mlruns
   ```
5. Run Streamlit app (ensure models are saved to `models/`):
   ```bash
   streamlit run app/streamlit_app.py
   ```

## MLflow registry
This scaffold logs runs to a tracking URI. For team usage, run an MLflow tracking server and set `--mlflow_uri` appropriately. Use the MLflow Python API or UI to register models into the Model Registry.

