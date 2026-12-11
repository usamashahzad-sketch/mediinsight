"""MediInsight backend - Stage 1: data loading, quality, leakage-safe task definitions, analytics."""
from pathlib import Path
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

URL = "https://raw.githubusercontent.com/venkatsubbarao123/Hospital-patient-and-healthcare-analytics/main/data/hospital_admissions_data.csv"
LOCAL = Path(__file__).parent / "data" / "hospital_admissions_data.csv"
IDS = ["admission_id", "patient_id"]
ADM = ["age","gender","department","diagnosis","insurance_type","admission_type","month","dayofweek","is_weekend"]

# Leakage-safe feature sets per task, with documented prediction time
TASKS = {
 "readmission": dict(target="is_readmission_30d", type="binary_classification", prediction_time="At admission",
   features=ADM, excluded=["discharge_status","length_of_stay_days","billing_amount","patient_satisfaction"]),
 "length_of_stay": dict(target="length_of_stay_days", type="regression", prediction_time="At admission",
   features=ADM, excluded=["billing_amount","discharge_status","patient_satisfaction","is_readmission_30d"]),
 "billing": dict(target="billing_amount", type="regression", prediction_time="At admission (LOS excluded: unknown until discharge)",
   features=ADM, excluded=["length_of_stay_days","discharge_status","patient_satisfaction","is_readmission_30d"]),
 "discharge": dict(target="discharge_status", type="multiclass_classification", prediction_time="Retrospective analysis (not a clinical tool)",
   features=ADM[:6]+["length_of_stay_days","billing_amount","month"], excluded=["patient_satisfaction","is_readmission_30d"]),
}

RAW = pd.read_csv(LOCAL if LOCAL.exists() else URL)

def clean(df):
    d = df.drop_duplicates().copy()
    d["admission_date"] = pd.to_datetime(d["admission_date"], errors="coerce")
    for c in ["department","diagnosis","gender","insurance_type","admission_type","discharge_status"]:
        d[c] = d[c].astype(str).str.strip()
    d["is_readmission_30d"] = d["is_readmission_30d"].astype(bool)
    d["month"] = d.admission_date.dt.month; d["dayofweek"] = d.admission_date.dt.dayofweek
    d["is_weekend"] = (d.dayofweek >= 5).astype(int); d["year"] = d.admission_date.dt.year
    return d  # missing satisfaction kept; imputed only inside model pipelines

DF = clean(RAW)
def f(x): return None if pd.isna(x) else round(float(x), 2)

app = FastAPI(title="MediInsight API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/api/health")
def health(): return {"status": "ok", "rows": len(DF), "source": URL}

@app.get("/api/dataset/overview")
def ds_overview():
    return {"rows": len(RAW), "columns": RAW.shape[1], "source": URL, "date_min": str(DF.admission_date.min().date()),
            "date_max": str(DF.admission_date.max().date()),
            "class_balance": {"readmitted": int(DF.is_readmission_30d.sum()), "not_readmitted": int((~DF.is_readmission_30d).sum())}}

@app.get("/api/dataset/columns")
def columns():
    return [{"name": c, "dtype": str(RAW[c].dtype), "missing": int(RAW[c].isna().sum()), "unique": int(RAW[c].nunique()),
             "role": "identifier" if c in IDS else "feature/target"} for c in RAW.columns]

@app.get("/api/dataset/preview")
def preview(limit: int = 12):
    p = RAW.head(min(limit, 100)).copy(); p["patient_id"] = p["patient_id"].str[:2] + "•••" + p["patient_id"].str[-2:]
    return p.astype(object).where(p.notna(), None).to_dict("records")

@app.get("/api/dataset/tasks")
def tasks(): return TASKS

@app.get("/api/dataset/quality")
def quality():
    n = len(RAW); num = ["age","length_of_stay_days","billing_amount","patient_satisfaction"]
    miss = (RAW.isna().mean()*100).round(2); out = {}
    for c in num:
        s = RAW[c].dropna(); q1, q3 = s.quantile([.25,.75]); i = q3-q1
        out[c] = int(((s < q1-1.5*i) | (s > q3+1.5*i)).sum())
    invalid = {"age_out_of_range": int(((RAW.age<0)|(RAW.age>120)).sum()), "non_positive_los": int((RAW.length_of_stay_days<=0).sum()),
               "non_positive_billing": int((RAW.billing_amount<=0).sum()),
               "satisfaction_outside_1_5": int(((RAW.patient_satisfaction<1)|(RAW.patient_satisfaction>5)).sum()),
               "unparseable_dates": int(pd.to_datetime(RAW.admission_date, errors="coerce").isna().sum())}
    dups = int(RAW.duplicated().sum()); dup_ids = int(RAW.admission_id.duplicated().sum())
    pen = {"missing": min(25, float(miss.mean())*5), "duplicates": min(25, (dups+dup_ids)/n*100*5),
           "invalid": min(25, sum(invalid.values())/n*100*5), "outliers": min(25, sum(out.values())/(n*len(num))*100*0.5)}
    return {"score": round(100-sum(pen.values()),1), "penalties": {k: round(v,2) for k,v in pen.items()},
            "formula": "100 − missing (mean % × 5) − duplicates (% × 5) − invalid (% × 5) − outliers (% × 0.5); each capped at 25",
            "missing_pct": miss.to_dict(), "duplicate_rows": dups, "duplicate_admission_ids": dup_ids, "outliers_iqr": out, "invalid": invalid,
            "repeat_patients": int(RAW.patient_id.duplicated().sum()),
            "actions": ["Parsed admission_date; derived month, day-of-week, weekend flag, year",
                        "Trimmed whitespace in categorical columns",
                        "Kept all rows with missing satisfaction; median imputation happens only inside pipelines, fitted on training data",
                        "IQR outliers flagged but not removed: long stays and high bills are plausible clinical cases",
                        "admission_id and patient_id are identifiers; patient_id is used only for grouped splitting",
                        "Encoding and scaling are deferred to per-model sklearn Pipelines (Stage 2) to prevent leakage"]}

from ml import router
from analytics import router as arouter
from reports import router as rrouter
app.include_router(router); app.include_router(arouter); app.include_router(rrouter)
