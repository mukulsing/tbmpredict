# TBM Outcome Predictor

AI-powered web application for predicting 6-month Modified Rankin Scale (MRS) outcome in Tubercular Meningitis patients using XGBoost.

## Features
- Predicts 6-month MRS outcome (Good: 0–2 / Poor: 3–5)
- Takes 25 key clinical features as input
- Shows probability, MRS scale, and risk stratification
- Built with Flask + XGBoost

## Project Structure
```
tbm-predictor/
├── app.py               ← Flask application
├── requirements.txt     ← Python dependencies
├── Procfile             ← Render/Heroku startup command
├── runtime.txt          ← Python version
├── model/
│   └── tbm_xgb_mrs6.pkl ← Trained XGBoost model
└── templates/
    └── index.html       ← Frontend UI
```

## Deploy on Render

1. Push this folder to a GitHub repository
2. Go to https://render.com → New → Web Service
3. Connect your GitHub repository
4. Set the following:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120`
   - **Environment:** Python
5. Click Deploy

## Local Development

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:5000
```

## Input Features

| Feature | Description |
|---------|-------------|
| Age | Patient age in years |
| Sex | Male / Female |
| GCS | Glasgow Coma Scale (3–15) |
| Temperature | Body temp in °F |
| Pulse | Heart rate /min |
| SpO₂ | Oxygen saturation % |
| Duration of Headache | Months |
| Altered Sensorium | Yes/No |
| Seizures | Yes/No |
| Raised ICP | Yes/No |
| Ophthalmoplegia | Yes/No |
| Hemiplegia | Yes/No |
| Cranial Nerve Palsy | Yes/No |
| Infarcts (MRI) | Yes/No |
| Weight Loss | Yes/No |
| TLC | Total leucocyte count |
| Neutrophils | % |
| Sodium (Na) | mEq/L |
| Urea | mg/dL |
| Blood Sugar | mg/dL |
| Bilirubin | mg/dL |
| CSF Cell Count | cells/µL |
| CSF Glucose | mg/dL |
| CSF:Blood Glucose Ratio | ratio |

## Disclaimer
For research and clinical decision support only. Not a substitute for clinical judgment.
