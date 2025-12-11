"""
predict.py (MLflow Registry Version)
Load models from MLflow Model Registry and expose a predict function + CLI.
Usage:
    python -m src.predict --input_json '{"City":"CityA","BHK":3,...}'
"""

import argparse
import json
import pandas as pd
import mlflow


# Connect to your MLflow Tracking Server
MLFLOW_URI = "http://127.0.0.1:5000"
mlflow.set_tracking_uri(MLFLOW_URI)


def load_models():
    """
    Load classifier and regressor models from MLflow Model Registry (Production stage).
    """
    clf = mlflow.pyfunc.load_model("models:/RealEstateClassifier/Production")
    reg = mlflow.pyfunc.load_model("models:/RealEstateRegressor/Production")
    return clf, reg


def predict_single(input_dict):
    """
    Makes predictions using MLflow-registered models.
    """
    clf, reg = load_models()

    df = pd.DataFrame([input_dict])

    # MLflow pyfunc model uses .predict on DataFrame
    clf_pred = int(clf.predict(df)[0])

    # If classifier supports predict_proba, expose it (MLflow sklearn models do)
    clf_prob = None
    try:
        # Load underlying native model
        native_clf = clf._model_impl.model  # MLflow loads wrapper; actual model is inside
        clf_prob = float(native_clf.predict_proba(df)[0][1])
    except:
        clf_prob = None

    reg_pred = float(reg.predict(df)[0])

    return {
        "clf_pred": clf_pred,
        "clf_prob": clf_prob,
        "reg_pred": reg_pred
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_json", required=True, help="JSON string for single prediction input")
    args = parser.parse_args()

    input_dict = json.loads(args.input_json)
    out = predict_single(input_dict)

    print(json.dumps(out, indent=2))
