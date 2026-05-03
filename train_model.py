"""
train_model.py
--------------
Run this script ONCE locally to train the XGBoost model and save it.
Commit the generated model/ files to your git repo before deploying on Render.

Usage:
    python train_model.py --data path/to/AI_TBM_Data.xlsx
"""

import argparse
import os
import warnings
import json

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score,
    classification_report
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import joblib
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ────────────────────────────────────────────────────────────────────────────
# FEATURE DEFINITIONS  (must stay in sync with app.py)
# ────────────────────────────────────────────────────────────────────────────
FEATURES = [
    "age", "sex",
    "gcs",
    "fever", "headache", "altered_sensorium", "seizures",
    "vomiting", "neck_pain", "weight_loss",
    "cranial_nerve_palsies", "raised_icp", "behavioural_changes",
    "hydrocephalus", "basal_exudates", "infarcts", "tuberculomas",
    "meningeal_enhancement",
    "bp_systolic", "bp_diastolic", "rr", "spo2", "temp",
    "csf_protein", "csf_glucose", "csf_count",
    "blood_sugar", "na", "k",
    "past_atb", "cbnaat",
    # engineered
    "bp_map", "nrl", "symptom_burden", "neurological_burden",
    "csf_glucose_ratio", "gcs_severity",
]

TARGET = "mrs6_poor"     # 1 = MRS 3-6 (poor), 0 = MRS 0-2 (good)


def load_and_preprocess(path: str):
    df = pd.read_excel(path)

    # ── Target ────────────────────────────────────────────────────────────
    mrs = pd.to_numeric(df["MRS (6 months)"], errors="coerce")
    mask = mrs.notna()
    df = df[mask].copy().reset_index(drop=True)
    mrs = mrs[mask].reset_index(drop=True)
    df[TARGET] = (mrs >= 3).astype(int)

    # ── Strip / upper ──────────────────────────────────────────────────────
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().str.upper()

    def yn(col):
        return df[col].map({"Y": 1.0, "N": 0.0}).astype(float) if col in df.columns else 0.0

    # ── Build feature dataframe ────────────────────────────────────────────
    X = pd.DataFrame()
    X["age"]   = pd.to_numeric(df["Age (years)"], errors="coerce")
    X["sex"]   = df["Sex"].map({"M": 0.0, "F": 1.0, "M ": 0.0})
    X["gcs"]   = pd.to_numeric(df["GCS (E+V+M out of 15)"], errors="coerce")

    X["fever"]              = yn("Fever (Y/N)")
    X["headache"]           = yn("Headache (Y/N)")
    X["altered_sensorium"]  = yn("Altered sensorium (Y/N)")
    X["seizures"]           = yn("Seizures (Y/N)")
    X["vomiting"]           = yn("Vomiting (Y/N)")
    X["neck_pain"]          = yn("Neck pain (Y/N)")
    X["weight_loss"]        = yn("Weight loss (Y/N)")
    X["cranial_nerve_palsies"] = df["Cranial nerve palsies"].map({"Y": 1.0, "N": 0.0}) if "Cranial nerve palsies" in df.columns else 0.0
    X["raised_icp"]         = df["Raised ICP"].map({"Y": 1.0, "N": 0.0}) if "Raised ICP" in df.columns else 0.0
    X["behavioural_changes"]= yn("Behavioural changes (Y/N)")

    X["hydrocephalus"]       = yn("Hydrocephalus (Y/N)")
    X["basal_exudates"]      = yn("Basal exudates (Y/N)")
    X["infarcts"]            = yn("Infarcts (Y/N)")
    X["tuberculomas"]        = yn("Tuberculomas (Y/N)")
    X["meningeal_enhancement"]= yn("Meningeal enhancement (Y/N)")

    # BP
    bp = df["BP (mmHg)"].astype(str).str.split("/", expand=True)
    X["bp_systolic"]  = pd.to_numeric(bp[0], errors="coerce")
    X["bp_diastolic"] = pd.to_numeric(bp[1], errors="coerce")

    X["rr"]           = pd.to_numeric(df["RR (/min)"],   errors="coerce")
    X["spo2"]         = pd.to_numeric(df["SpO2 (%)"],    errors="coerce")
    X["temp"]         = pd.to_numeric(df["Temp (°F)"],   errors="coerce")
    X["csf_protein"]  = pd.to_numeric(df["Protein (mg/dL)"],       errors="coerce")
    X["csf_glucose"]  = pd.to_numeric(df["Glucose (mg/dL)"],       errors="coerce")
    X["csf_count"]    = pd.to_numeric(df["CSF Count (cells/µL)"],  errors="coerce")
    X["blood_sugar"]  = pd.to_numeric(df["Blood sugar (mg/dl)"],   errors="coerce")
    X["na"]           = pd.to_numeric(df["Na (mEQ/L)"],            errors="coerce")
    X["k"]            = pd.to_numeric(df["K (mmol/L)"],            errors="coerce")

    X["past_atb"] = yn("Past anti-TB treatment (Y/N)")
    X["cbnaat"]   = (df["CBNAAT (Positive/Negative)"].astype(str).str.upper() == "POSITIVE").astype(float) \
                    if "CBNAAT (Positive/Negative)" in df.columns else 0.0

    # Engineered
    X["bp_map"]              = X["bp_diastolic"] + (X["bp_systolic"] - X["bp_diastolic"]) / 3
    X["nrl"]                 = X.get("neutrophils", 0) / (X.get("lymphocytes", 1) + 1e-3) if False else 0.0  # not available at UI
    X["symptom_burden"]      = X["fever"] + X["headache"] + X["vomiting"] + X["neck_pain"] + X["weight_loss"]
    X["neurological_burden"] = X["altered_sensorium"] + X["seizures"] + X["cranial_nerve_palsies"] + X["raised_icp"]
    X["csf_glucose_ratio"]   = X["csf_glucose"] / (X["blood_sugar"] + 1e-3)
    X["gcs_severity"]        = (X["gcs"] <= 8).astype(float) + (X["gcs"] <= 12).astype(float)

    # Keep only defined features (in order)
    X = X.reindex(columns=FEATURES, fill_value=np.nan)
    y = df[TARGET].copy()

    # KNN impute
    imp = KNNImputer(n_neighbors=5)
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=FEATURES)

    return X_imp, y, imp


def tune_and_train(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_res, y_res = smote.fit_resample(X, y)

    def objective(trial):
        params = dict(
            n_estimators     = trial.suggest_int("n_estimators", 50, 400),
            max_depth        = trial.suggest_int("max_depth", 2, 8),
            learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            subsample        = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha        = trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            reg_lambda       = trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True),
            min_child_weight = trial.suggest_int("min_child_weight", 1, 10),
        )
        model = xgb.XGBClassifier(
            **params, eval_metric="logloss",
            random_state=42, verbosity=0
        )
        return cross_val_score(
            model, X_res, y_res, cv=cv, scoring="roc_auc"
        ).mean()

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=60, show_progress_bar=True)
    print(f"\nBest CV AUC: {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    best = xgb.XGBClassifier(
        **study.best_params,
        eval_metric="logloss",
        random_state=42, verbosity=0
    )
    best.fit(X_res, y_res)

    # CV report on resampled
    preds = best.predict(X)
    probs = best.predict_proba(X)[:, 1]
    print("\nFull-data metrics (indicative):")
    print(classification_report(y, preds))
    print(f"AUC-ROC: {roc_auc_score(y, probs):.4f}")

    return best, study.best_params


def main(data_path):
    os.makedirs("model", exist_ok=True)

    print("Loading and preprocessing data …")
    X, y, imputer = load_and_preprocess(data_path)
    print(f"Dataset: {X.shape}, target distribution:\n{y.value_counts()}")

    print("\nScaling features …")
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FEATURES)

    print("\nTuning XGBoost (60 Optuna trials) …")
    model, best_params = tune_and_train(X_scaled, y)

    # Save artefacts
    joblib.dump(model,   "model/xgb_mrs6.pkl")
    joblib.dump(scaler,  "model/scaler.pkl")
    joblib.dump(imputer, "model/imputer.pkl")
    with open("model/features.json", "w") as f:
        json.dump(FEATURES, f)
    with open("model/best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    print("\n✅  Model artefacts saved to model/")
    print("    model/xgb_mrs6.pkl")
    print("    model/scaler.pkl")
    print("    model/imputer.pkl")
    print("    model/features.json")
    print("\nNow commit the model/ folder and deploy on Render.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to the TBM Excel file")
    args = parser.parse_args()
    main(args.data)
