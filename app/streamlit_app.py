"""
streamlit_app.py - Real Estate Investment Advisor (Streamlit UI)

Features:
- Load "Production" models from MLflow Model Registry (models:/RealEstateClassifier/Production)
- Fallback to local joblib saved pipelines (models/clf_pipeline.joblib and models/reg_pipeline.joblib)
- Build single-row input matching training features + categories to avoid "columns missing" errors
- Populate dropdowns from processed CSV if available
- Show model metadata, prediction, probability/confidence, and the input row for debugging
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import mlflow
from mlflow.tracking import MlflowClient
from datetime import datetime
from typing import Tuple

st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")
st.title("Real Estate Investment Advisor (Demo)")

# ---------------- CONFIG ----------------
# MLflow tracking URI (change if needed)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient(tracking_uri=MLFLOW_URI)

# processed CSV path options (use whichever exists)
POSSIBLE_PROC_PATHS = [
    r"D:\Internships\Labmintex\projects to submit by me\Real Estate Analysis\data\india_housing_prices_cleaned_with_targets.csv",
    "/mnt/data/india_housing_prices_cleaned_with_targets.csv",
    "data/processed/india_housing_prices_cleaned_with_targets.csv",
    "data/india_housing_prices_cleaned_with_targets.csv",
]

# local joblib fallback (if MLflow registry unavailable)
LOCAL_MODEL_DIRS = [
    "models",  # project models folder
    "/mnt/data/models",
    r"D:\Internships\Labmintex\projects to submit by me\Real Estate Analysis\models"
]
LOCAL_CLF_JOBLIB = "clf_pipeline.joblib"
LOCAL_REG_JOBLIB = "reg_pipeline.joblib"

# FEATURES (must match what you used during training)
FEATURE_COLS = [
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
CAT_COLS = ["City", "Property_Type", "Furnished_Status", "Owner_Type"]
ORDERED_COLS = FEATURE_COLS + CAT_COLS

# ---------------- HELPERS ----------------
def find_processed_csv() -> str:
    for p in POSSIBLE_PROC_PATHS:
        if os.path.exists(p):
            return p
    return None

@st.cache_data(ttl=3600)
def load_dropdowns(proc_path: str = None):
    """Return dropdown lists for City, Property_Type, Owner_Type, Furnished_Status."""
    cities = ["Unknown"]
    ptypes = ["Apartment", "House", "Villa"]
    owners = ["Individual", "Builder", "Agent"]
    furns = ["Unfurnished", "Semi", "Fully"]
    path = proc_path or find_processed_csv()
    if path:
        try:
            # read only the columns we need if they exist
            cols_needed = [c for c in ["City", "Property_Type", "Owner_Type", "Furnished_Status"] if c in pd.read_csv(path, nrows=1).columns]
            if cols_needed:
                dft = pd.read_csv(path, usecols=cols_needed)
                if "City" in dft.columns:
                    cities = sorted(dft["City"].dropna().unique().tolist()) or cities
                if "Property_Type" in dft.columns:
                    ptypes = sorted(dft["Property_Type"].dropna().unique().tolist()) or ptypes
                if "Owner_Type" in dft.columns:
                    owners = sorted(dft["Owner_Type"].dropna().unique().tolist()) or owners
                if "Furnished_Status" in dft.columns:
                    furns = sorted(dft["Furnished_Status"].dropna().unique().tolist()) or furns
        except Exception:
            pass
    return cities, ptypes, owners, furns

@st.cache_data(ttl=3600)
def load_metadata(model_name: str):
    """Return a small serializable dict of metadata for the registered model (safe to cache)."""
    try:
        versions = client.get_latest_versions(model_name)
        prod = None
        for v in versions:
            aliases = list(v.aliases) if getattr(v, "aliases", None) is not None else []
            if "Production" in aliases:
                prod = v
                break
        if prod is None and versions:
            prod = versions[0]
        if prod is None:
            return None
        aliases = list(prod.aliases) if getattr(prod, "aliases", None) is not None else []
        meta = {
            "name": model_name,
            "version": str(prod.version),
            "run_id": str(prod.run_id),
            "source": str(prod.source),
            "aliases": aliases,
            "creation_timestamp": int(prod.creation_timestamp) if getattr(prod, "creation_timestamp", None) is not None else None,
        }
        return meta
    except Exception as e:
        return {"error": str(e)}

@st.cache_resource
def load_models_from_registry_or_local() -> Tuple[object, object]:
    """
    Try to load models from MLflow Model Registry (Production alias).
    If that fails, attempt to load local joblib pipelines from candidate directories.
    Returns (clf, reg) pyfunc-like objects (if joblib sklearn pipelines they behave similarly).
    """
    # 1) try MLflow registry (Production alias)
    try:
        clf = mlflow.pyfunc.load_model(f"models:/RealEstateClassifier/Production")
        reg = mlflow.pyfunc.load_model(f"models:/RealEstateRegressor/Production")
        return clf, reg
    except Exception:
        # fallback: search for local joblib files
        for d in LOCAL_MODEL_DIRS:
            clf_path = os.path.join(d, LOCAL_CLF_JOBLIB)
            reg_path = os.path.join(d, LOCAL_REG_JOBLIB)
            if os.path.exists(clf_path) and os.path.exists(reg_path):
                try:
                    clf = joblib.load(clf_path)
                    reg = joblib.load(reg_path)
                    return clf, reg
                except Exception:
                    continue
    # If no model found, raise
    raise RuntimeError("Could not load models from MLflow registry or local joblib files. Check MLflow server or models folder.")

def compute_confidence_text(prob: float) -> str:
    if prob is None:
        return "Confidence unavailable"
    p = float(prob)
    if p >= 0.9:
        return f"Very high confidence ({p:.2%})"
    if p >= 0.75:
        return f"High confidence ({p:.2%})"
    if p >= 0.6:
        return f"Moderate confidence ({p:.2%})"
    if p >= 0.5:
        return f"Low confidence ({p:.2%})"
    return f"Very low confidence ({p:.2%})"

# ---------------- UI: model metadata ----------------
st.sidebar.header("Model & Data Info")
clf_meta = load_metadata("RealEstateClassifier")
reg_meta = load_metadata("RealEstateRegressor")
if clf_meta:
    if "error" in clf_meta:
        st.sidebar.error(f"Classifier metadata error: {clf_meta['error']}")
    else:
        st.sidebar.markdown(f"**Classifier**: {clf_meta['name']}  \nversion: **{clf_meta['version']}**  \naliases: {', '.join(clf_meta.get('aliases',[]))}")
else:
    st.sidebar.info("Classifier metadata not available")

if reg_meta:
    if "error" in reg_meta:
        st.sidebar.error(f"Regressor metadata error: {reg_meta['error']}")
    else:
        st.sidebar.markdown(f"**Regressor**: {reg_meta['name']}  \nversion: **{reg_meta['version']}**  \naliases: {', '.join(reg_meta.get('aliases',[]))}")
else:
    st.sidebar.info("Regressor metadata not available")

processed_csv_path = find_processed_csv()
st.sidebar.markdown(f"Processed CSV: `{processed_csv_path or 'Not found'}`")

# ---------------- UI: input form ----------------
cities, prop_types, owner_types, furn_options = load_dropdowns(processed_csv_path)

col1, col2 = st.columns([1, 1.2])
with col1:
    st.subheader("Property input")
    city = st.selectbox("City", options=cities, index=0)
    property_type = st.selectbox("Property Type", options=prop_types, index=0)
    owner_type = st.selectbox("Owner Type", options=owner_types, index=0)
    bhk = st.number_input("BHK", min_value=1, max_value=10, value=2)
    size = st.number_input("Size (SqFt)", min_value=100, max_value=10000, value=800)
    price = st.number_input("Current Price (Lakhs)", min_value=1.0, value=50.0)
    year_built = st.number_input("Year Built (optional, 0 if unknown)", min_value=0, value=0)
    furnished_status = st.selectbox("Furnished Status", options=furn_options, index=0)
    nearby_schools = st.number_input("Nearby Schools (count)", min_value=0, value=1)
    nearby_hospitals = st.number_input("Nearby Hospitals (count)", min_value=0, value=1)
    amenities_count = st.number_input("Amenities count", min_value=0, value=2)
    parking = st.number_input("Parking spots", min_value=0, value=1)
    is_ready_answer = st.selectbox("Is property ready to move?", options=["Yes", "No"], index=0)
    submit = st.button("Evaluate")

with col2:
    st.subheader("Prediction & Explanation")
    invest_placeholder = st.empty()
    price_placeholder = st.empty()
    prob_placeholder = st.empty()
    input_preview = st.empty()
    shap_placeholder = st.empty()

# ---------------- Prediction logic ----------------
if submit:
    # derived values
    price_per_sqft = price * 100000.0 / size if size > 0 else 0.0
    school_hospital_score = float(nearby_schools) + float(nearby_hospitals)
    is_furnished_flag = 1 if str(furnished_status).lower().startswith("f") or "full" in str(furnished_status).lower() else 0
    has_parking_flag = 1 if parking > 0 else 0
    is_ready_flag = 1 if str(is_ready_answer).lower().startswith("y") else 0

    # Age_of_Property: compute from year_built or fallback to median from processed csv or default 5
    if int(year_built) > 0:
        age = datetime.now().year - int(year_built)
    else:
        age = 5
        try:
            if processed_csv_path:
                tmp = pd.read_csv(processed_csv_path, usecols=["Age_of_Property"])
                if "Age_of_Property" in tmp.columns:
                    median_age = int(tmp["Age_of_Property"].median()) if tmp["Age_of_Property"].notnull().any() else 5
                    age = median_age
        except Exception:
            age = 5

    # build the input dict (ensure all columns used in training are present)
    input_dict = {
        # numeric/features
        "Price_per_SqFt": price_per_sqft,
        "Size_in_SqFt": size,
        "BHK": bhk,
        "Age_of_Property": age,
        "amenities_count": amenities_count,
        "school_hospital_score": school_hospital_score,
        "is_furnished": is_furnished_flag,
        "has_parking": has_parking_flag,
        "is_ready_to_move": is_ready_flag,
        # categorical
        "City": city,
        "Property_Type": property_type,
        "Furnished_Status": furnished_status,
        "Owner_Type": owner_type,
    }

    # defensively ensure ordering and presence
    for c in ORDERED_COLS:
        if c not in input_dict:
            input_dict[c] = 0 if c in FEATURE_COLS else "Unknown"

    row = pd.DataFrame([input_dict])[ORDERED_COLS]

    # show the row for debug
    input_preview.subheader("Input row sent to model (debug)")
    input_preview.dataframe(row.T)

    # load models
    try:
        clf, reg = load_models_from_registry_or_local()
    except Exception as e:
        st.error(f"Could not load models: {e}")
        st.stop()

    # predict (safe)
    invest_pred = None
    invest_prob = None
    future_price = None

    # classifier - prob
    try:
        if hasattr(clf, "predict_proba"):
            invest_prob = float(clf.predict_proba(row)[:, 1][0])
        else:
            # some pyfuncs expose predict_proba via underlying model - try fallback
            try:
                native = getattr(clf, "_model_impl", None)
                if native and hasattr(native, "model") and hasattr(native.model, "predict_proba"):
                    invest_prob = float(native.model.predict_proba(row)[:, 1][0])
            except Exception:
                invest_prob = None
    except Exception:
        invest_prob = None

    # classifier - predict
    try:
        invest_pred = int(clf.predict(row)[0])
    except Exception as e:
        st.error(f"Model prediction failed: {e}")
        invest_pred = None

    # regressor - predict
    try:
        future_price = float(reg.predict(row)[0])
    except Exception as e:
        st.error(f"Regressor prediction failed: {e}")
        future_price = None

    # display results
    invest_text = "Yes" if invest_pred == 1 else "No"
    invest_placeholder.metric("Good Investment?", invest_text, delta=f"{invest_prob:.2f}" if invest_prob is not None else "N/A")
    price_placeholder.metric("Estimated Price after 5 years (Lakhs)", f"{future_price:.2f}" if future_price is not None else "N/A")
    prob_placeholder.info(f"Confidence: {compute_confidence_text(invest_prob)}")

    # optional: SHAP explainability (not enabled by default, may be slow)
    with st.expander("Explain prediction (SHAP) - optional"):
        try:
            import shap
            shap.warning("Computing SHAP (may be slow)...")
            # Try to fetch native sklearn model for SHAP usage
            native = getattr(clf, "_model_impl", None)
            model_obj = getattr(native, "model", None) if native is not None else None
            if model_obj is None:
                st.info("SHAP requires an sklearn-like model available. If not available, SHAP is skipped.")
            else:
                # use a single-row background - quick explanation
                explainer = shap.Explainer(model_obj, pd.DataFrame([row.iloc[0].values], columns=row.columns))
                sv = explainer(row)
                # convert to simple summary
                try:
                    vals = sv.values[0]
                except Exception:
                    vals = np.array(sv)[0]
                feat_df = pd.DataFrame({"feature": row.columns, "shap_value": vals})
                feat_df["abs_shap"] = feat_df["shap_value"].abs()
                feat_df = feat_df.sort_values("abs_shap", ascending=False).head(10)
                st.table(feat_df[["feature", "shap_value"]].assign(shap_value=lambda d: d["shap_value"].round(4)).set_index("feature"))
        except Exception as e:
            st.info("SHAP not available or failed. Install shap and ensure model is sklearn-like if you need SHAP.")
            st.write(str(e))

st.markdown("---")
st.caption("Models loaded from MLflow Model Registry (Production alias) or local joblib fallback. Update FEATURE_COLS/CAT_COLS if you retrain with a different schema.")
