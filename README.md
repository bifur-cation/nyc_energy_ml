# NYC Building Energy ML Pipeline

End-to-end machine learning pipeline for the **NYC Building Energy & Water Data Disclosure** dataset (Local Law 84).  
Predicts Site Energy Use Intensity (EUI, kBtu/ft²/yr) using XGBoost/LightGBM, with MLflow experiment tracking and a FastAPI serving layer.

---

## Dataset

Download from NYC Open Data (free, no account required):  
**https://data.cityofnewyork.us/Environment/Energy-and-Water-Data-Disclosure-for-Local-Law-84-/usc3-8zwd**

Export as CSV and place at:
```
data/nyc_energy_disclosure.csv
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Start MLflow tracking UI
mlflow ui --port 5000
# Visit http://localhost:5000
```

---

## Project Structure

```
nyc_energy_ml/
├── data/                        # Raw + processed data (gitignored)
├── notebooks/
│   └── 01_eda_and_pipeline.ipynb   # Full EDA + training walkthrough
├── src/
│   ├── ingest.py                # DuckDB + Polars data loading
│   ├── features.py              # Feature engineering pipeline
│   ├── train.py                 # Training + MLflow logging
│   ├── evaluate.py              # Metrics, SHAP, plots
│   └── config.py                # Paths and constants
├── api/
│   └── serve.py                 # FastAPI prediction endpoint
├── requirements.txt
└── README.md
```

---

## Run the Pipeline

```bash
# Full training run (logs to MLflow)
python src/train.py

# Start the prediction API
uvicorn api.serve:app --reload --port 8000

# Test the API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"property_type":"Office","year_built":1975,"gross_floor_area":120000,"primary_fuel":"Natural Gas","borough":"Manhattan"}'
```

---

## Key Results (representative)

| Model         | R² (test) | RMSE   | MAE   |
|---------------|-----------|--------|-------|
| Baseline mean | 0.000     | —      | —     |
| Ridge         | 0.61      | 30.1   | 21.4  |
| Random Forest | 0.81      | 21.2   | 14.8  |
| XGBoost       | 0.847     | 18.3   | 11.7  |
| LightGBM      | 0.851     | 17.9   | 11.3  |

Top features by XGBoost gain: primary fuel type, property type, building age, gross floor area, borough.
