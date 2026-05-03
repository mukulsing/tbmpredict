"""
TBM Outcome Predictor — Flask application
Predicts 6-month Modified Rankin Scale (MRS) outcome for TBM patients.
"""
import os, pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "tbm_xgb_mrs6.pkl")
with open(MODEL_PATH, "rb") as f:
    artifact = pickle.load(f)

model    = artifact["model"]
scaler   = artifact["scaler"]
features = artifact["features"]

MRS_LABELS = {
    0: "No symptoms",
    1: "No significant disability",
    2: "Slight disability",
    3: "Moderate disability",
    4: "Moderately severe disability",
    5: "Severe disability / Death",
}


def build_feature_vector(form_data):
    age  = float(form_data.get("age", 30))
    gcs  = float(form_data.get("gcs", 15))
    age_gcs = age * (15 - gcs)

    fnd_oph  = int(form_data.get("fnd_oph", 0))
    fnd_hemi = int(form_data.get("fnd_hemi", 0))
    fnd_any  = max(fnd_oph, fnd_hemi, int(form_data.get("fnd_any_extra", 0)))

    altered    = int(form_data.get("altered_sensorium", 0))
    seizures   = int(form_data.get("seizures", 0))
    cn_palsy   = int(form_data.get("cn_palsy", 0))
    raised_icp = int(form_data.get("raised_icp", 0))

    neurological_burden = altered + seizures + cn_palsy + fnd_any
    severity_score      = int(gcs <= 8) + raised_icp + fnd_any + altered

    row = {
        "FND_Oph":                       fnd_oph,
        "FND_Hemi":                      fnd_hemi,
        "FND_Any":                       fnd_any,
        "Neurological_Burden":           neurological_burden,
        "Severity_Score":                severity_score,
        "Infarcts__Y_N_":                int(form_data.get("infarcts", 0)),
        "Na__mEQ_L_":                    float(form_data.get("na", 140)),
        "Age_GCS":                       age_gcs,
        "Neutrophils":                   float(form_data.get("neutrophils", 60)),
        "GCS__E_V_M_out_of_15_":         gcs,
        "TLC":                           float(form_data.get("tlc", 8000)),
        "Age__years_":                   age,
        "SpO2____":                      float(form_data.get("spo2", 98)),
        "Pulse___min_":                  float(form_data.get("pulse", 80)),
        "Seizures__Y_N_":                seizures,
        "Urea__mg_dL_":                  float(form_data.get("urea", 25)),
        "Blood_sugar__mg_dl_":           float(form_data.get("blood_sugar", 90)),
        "Bilirubin__mg_dL_":             float(form_data.get("bilirubin", 0.8)),
        "CSF_Count__cells__L_":          float(form_data.get("csf_count", 100)),
        "CSF_Blood_ratio":               float(form_data.get("csf_blood_ratio", 0.3)),
        "Temp___F_":                     float(form_data.get("temp", 99)),
        "Duration_of_headache__Months_": float(form_data.get("duration_headache", 1)),
        "Sex":                           int(form_data.get("sex", 0)),
        "Glucose__mg_dL_":               float(form_data.get("glucose", 40)),
        "Weight_loss__Y_N_":             int(form_data.get("weight_loss", 0)),
    }

    vec = np.array([[row.get(f, 0) for f in features]], dtype=np.float32)
    return vec


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        vec        = build_feature_vector(request.form)
        vec_scaled = scaler.transform(vec)
        prob       = model.predict_proba(vec_scaled)[0]
        label      = int(model.predict(vec_scaled)[0])

        prob_poor = float(prob[1])
        prob_good = float(prob[0])

        if   prob_poor < 0.20: est_mrs = 0
        elif prob_poor < 0.35: est_mrs = 1
        elif prob_poor < 0.50: est_mrs = 2
        elif prob_poor < 0.65: est_mrs = 3
        elif prob_poor < 0.80: est_mrs = 4
        else:                  est_mrs = 5

        if   prob_poor < 0.25: risk, risk_class = "Low Risk",      "low"
        elif prob_poor < 0.60: risk, risk_class = "Moderate Risk", "moderate"
        else:                  risk, risk_class = "High Risk",      "high"

        return jsonify({
            "outcome":    "POOR" if label == 1 else "GOOD",
            "prob_good":  round(prob_good * 100, 1),
            "prob_poor":  round(prob_poor * 100, 1),
            "est_mrs":    est_mrs,
            "mrs_label":  MRS_LABELS[est_mrs],
            "risk":       risk,
            "risk_class": risk_class,
            "success":    True,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
