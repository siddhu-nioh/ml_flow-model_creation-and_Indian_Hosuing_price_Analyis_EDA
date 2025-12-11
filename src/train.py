"""
train.py
Train classifier and regressor pipelines, log metrics to MLflow, and save joblib artifacts.

Usage example:
    python -m src.train --input data/india_housing_prices_cleaned_with_targets.csv --models_dir models --mlflow_uri http://127.0.0.1:5000
"""
import argparse
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def build_pipelines(feature_cols, cat_cols, use_xgb=False):
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preproc = ColumnTransformer(
        [("num", num_pipe, feature_cols), ("cat", cat_pipe, cat_cols)],
        remainder="drop",
    )

    if use_xgb:
        try:
            from xgboost import XGBClassifier, XGBRegressor

            clf_model = XGBClassifier(
                use_label_encoder=False, eval_metric="logloss", verbosity=0
            )
            reg_model = XGBRegressor(objective="reg:squarederror", verbosity=0)
        except Exception as e:
            print("XGBoost import failed. Falling back to RandomForest.", e)
            clf_model = RandomForestClassifier(n_estimators=200, random_state=42)
            reg_model = RandomForestRegressor(n_estimators=200, random_state=42)
    else:
        clf_model = RandomForestClassifier(n_estimators=200, random_state=42)
        reg_model = RandomForestRegressor(n_estimators=200, random_state=42)

    clf_pipeline = Pipeline([("preproc", preproc), ("model", clf_model)])
    reg_pipeline = Pipeline([("preproc", preproc), ("model", reg_model)])
    return clf_pipeline, reg_pipeline


def train_and_log(
    input_csv,
    models_dir,
    mlflow_uri="http://127.0.0.1:5000",
    test_size=0.2,
    random_state=42,
):
    os.makedirs(models_dir, exist_ok=True)

    # 1) Load data
    df = pd.read_csv(input_csv)

    # 2) Select features used in pipeline
    feature_cols = [
        "Price_per_SqFt",
        "Size_in_SqFt",
        "BHK",
        "Age_of_Property",
        "amenities_count",
        "school_hospital_score",
        "is_furnished",
        "has_parking",
        "is_ready_to_move",
    ]
    cat_cols = ["City", "Property_Type", "Furnished_Status", "Owner_Type"]

    feature_cols = [c for c in feature_cols if c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]

    X = df[feature_cols + cat_cols].copy()
    y_clf = df["good_investment_label"]
    y_reg = df["future_price_5y"]

    # 3) Train/test split
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X,
        y_clf,
        test_size=test_size,
        random_state=random_state,
        stratify=y_clf,
    )
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X,
        y_reg,
        test_size=test_size,
        random_state=random_state,
    )

    # 4) Build models
    use_xgb = True
    clf_pipeline, reg_pipeline = build_pipelines(
        feature_cols, cat_cols, use_xgb=use_xgb
    )

    # 5) Fit
    clf_pipeline.fit(X_train_clf, y_train_clf)
    reg_pipeline.fit(X_train_reg, y_train_reg)

    # 6) Metrics
    y_pred_clf = clf_pipeline.predict(X_test_clf)
    acc = accuracy_score(y_test_clf, y_pred_clf)
    f1 = f1_score(y_test_clf, y_pred_clf)

    y_pred_reg = reg_pipeline.predict(X_test_reg)
    rmse = mean_squared_error(y_test_reg, y_pred_reg, squared=False)
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)

    # 7) MLflow logging
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("real_estate_investor_experiment")

    with mlflow.start_run() as run:
        # Params
        mlflow.log_param(
            "clf_model", type(clf_pipeline.named_steps["model"]).__name__
        )
        mlflow.log_param(
            "reg_model", type(reg_pipeline.named_steps["model"]).__name__
        )
        mlflow.log_param("features", ",".join(feature_cols + cat_cols))

        # Metrics
        mlflow.log_metric("clf_accuracy", float(acc))
        mlflow.log_metric("clf_f1", float(f1))
        mlflow.log_metric("reg_rmse", float(rmse))
        mlflow.log_metric("reg_mae", float(mae))
        mlflow.log_metric("reg_r2", float(r2))

        # 8) Save local joblib artifacts (optional but useful)
        clf_path = os.path.join(models_dir, "clf_pipeline.joblib")
        reg_path = os.path.join(models_dir, "reg_pipeline.joblib")
        joblib.dump(clf_pipeline, clf_path)
        joblib.dump(reg_pipeline, reg_path)

        # 9) Log models to MLflow in a way they can be registered
        # These URIs will be:
        # runs:/<RUN_ID>/clf_model
        # runs:/<RUN_ID>/reg_model
        mlflow.sklearn.log_model(clf_pipeline, artifact_path="clf_model")
        mlflow.sklearn.log_model(reg_pipeline, artifact_path="reg_model")

        print("MLflow run id:", run.info.run_id)

    # return metrics & save locations
    return {
        "acc": acc,
        "f1": f1,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "clf_path": clf_path,
        "reg_path": reg_path,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", required=True, help="Cleaned CSV with targets"
    )
    parser.add_argument(
        "--models_dir",
        default="models",
        help="Directory to save models (joblib)",
    )
    parser.add_argument(
        "--mlflow_uri",
        default="http://127.0.0.1:5000",
        help="MLflow tracking URI",
    )
    args = parser.parse_args()

    results = train_and_log(
        args.input,
        args.models_dir,
        args.mlflow_uri,
    )
    print("Training complete. Results:", results)
