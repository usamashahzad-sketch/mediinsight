"""Filtered analytics endpoints. Every endpoint honours the global filters."""
import json
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from main import DF

router = APIRouter()
AGE_BINS = [-1,17,39,59,74,200]; AGE_LAB = ["0-17","18-39","40-59","60-74","75+"]
D = DF.assign(age_group=pd.cut(DF.age, AGE_BINS, labels=AGE_LAB))

def flt(start: str|None=None, end: str|None=None, department: str|None=None, diagnosis: str|None=None, gender: str|None=None,
        age_min: int|None=None, age_max: int|None=None, insurance_type: str|None=None, admission_type: str|None=None, discharge_status: str|None=None):
    d = D
    if start: d = d[d.admission_date >= start]
    if end: d = d[d.admission_date <= end]
    if age_min is not None: d = d[d.age >= age_min]
    if age_max is not None: d = d[d.age <= age_max]
    for col, v in dict(department=department, diagnosis=diagnosis, gender=gender, insurance_type=insurance_type, admission_type=admission_type, discharge_status=discharge_status).items():
        if v: d = d[d[col].isin(v.split("|"))]
    return d

def js(df): return json.loads(df.to_json(orient="records"))
def r2(x): return None if pd.isna(x) else round(float(x), 2)
def by(d, col, top=None):
    g = d.groupby(col, observed=True).agg(admissions=("admission_id","count"), total_billing=("billing_amount","sum"), avg_billing=("billing_amount","mean"), avg_los=("length_of_stay_days","mean"),
        readmissions=("is_readmission_30d","sum"), readmission_rate=("is_readmission_30d", lambda s: s.mean()*100), satisfaction=("patient_satisfaction","mean")).round(2).reset_index().rename(columns={col:"name"})
    g["name"] = g["name"].astype(str); g = g.sort_values("admissions", ascending=False)
    return js(g.head(top) if top else g)

@router.get("/api/filters/options")
def options():
    return {c: sorted(D[c].unique().tolist()) for c in ["department","diagnosis","gender","insurance_type","admission_type","discharge_status"]} | {"age": [int(D.age.min()), int(D.age.max())], "date": [str(D.admission_date.min().date()), str(D.admission_date.max().date())]}

@router.get("/api/analytics/overview")
def overview(d: pd.DataFrame = Depends(flt)):
    if d.empty: return {"empty": True}
    return {"total_admissions": len(d), "unique_patients": int(d.patient_id.nunique()), "avg_age": r2(d.age.mean()), "avg_los": r2(d.length_of_stay_days.mean()), "total_billing": r2(d.billing_amount.sum()),
            "avg_billing": r2(d.billing_amount.mean()), "readmission_rate": r2(d.is_readmission_30d.mean()*100), "readmissions": int(d.is_readmission_30d.sum()), "avg_satisfaction": r2(d.patient_satisfaction.mean()),
            "satisfaction_missing": int(d.patient_satisfaction.isna().sum()), "top_diagnosis": d.diagnosis.mode()[0], "busiest_department": d.department.mode()[0]}

@router.get("/api/analytics/departments")
def departments(d: pd.DataFrame = Depends(flt)):
    if d.empty: return {"empty": True, "departments": [], "discharge": []}
    return {"departments": by(d, "department"), "discharge": js(pd.crosstab(d.department, d.discharge_status).reset_index().rename(columns={"department":"name"}))}

@router.get("/api/analytics/admissions")
def admissions(freq: str="M", by_department: bool=False, d: pd.DataFrame = Depends(flt)):
    if freq not in ("D","W","M"): raise HTTPException(400, "freq must be D, W or M")
    if d.empty: return {"empty": True, "series": [], "peaks": []}
    rule = {"D":"D","W":"W","M":"MS"}[freq]; t = d.set_index("admission_date")
    s = t.resample(rule).size(); out = {"series": [{"date": str(i.date()), "admissions": int(v)} for i, v in s.items()],
        "peaks": [{"date": str(i.date()), "admissions": int(v)} for i, v in s.sort_values(ascending=False).head(3).items()], "avg_per_period": r2(s.mean())}
    if by_department:
        top = d.department.value_counts().head(5).index.tolist(); p = t[t.department.isin(top)].groupby("department").resample(rule).size().unstack(0).fillna(0).astype(int)
        out["departments"] = top; out["dept_series"] = [{"date": str(i.date()), **{c: int(r[c]) for c in top}} for i, r in p.iterrows()]
    dow = d.groupby(d.admission_date.dt.day_name()).size().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).fillna(0)
    out["weekday"] = [{"name": k, "admissions": int(v)} for k, v in dow.items()]; return out

@router.get("/api/analytics/diagnoses")
def diagnoses(d: pd.DataFrame = Depends(flt)): return by(d, "diagnosis", 12) if not d.empty else []

@router.get("/api/analytics/financial")
def financial(d: pd.DataFrame = Depends(flt)):
    if d.empty: return {"empty": True}
    b = d.billing_amount; thr = float(b.quantile(.95)); hc = d[b >= thr]
    h = pd.cut(b, 10); hist = [{"range": f"{int(i.left/1000)}k–{int(i.right/1000)}k", "admissions": int(v)} for i, v in h.value_counts(sort=False).items()]
    top = hc.sort_values("billing_amount", ascending=False).head(12)
    return {"total": r2(b.sum()), "average": r2(b.mean()), "median": r2(b.median()), "p95_threshold": round(thr, 2), "high_cost_count": len(hc), "high_cost_share_of_total_pct": r2(hc.billing_amount.sum()/b.sum()*100),
            "by_department": by(d, "department"), "by_diagnosis": by(d, "diagnosis", 12), "by_insurance": by(d, "insurance_type"), "by_admission_type": by(d, "admission_type"), "histogram": hist,
            "high_cost": [{"admission": "ADM•••"+a[-3:], "department": x, "diagnosis": y, "admission_type": z, "los": int(l), "billing": r2(v)} for a, x, y, z, l, v in zip(top.admission_id, top.department, top.diagnosis, top.admission_type, top.length_of_stay_days, top.billing_amount)],
            "definition": "High-cost = billing at or above the 95th percentile of the filtered admissions."}

@router.get("/api/analytics/readmissions")
def readmissions(d: pd.DataFrame = Depends(flt)):
    if d.empty: return {"empty": True}
    return {"count": int(d.is_readmission_30d.sum()), "rate": r2(d.is_readmission_30d.mean()*100), "total": len(d), "by_department": by(d, "department"), "by_diagnosis": by(d, "diagnosis", 12),
            "by_insurance": by(d, "insurance_type"), "by_age_group": by(d, "age_group"), "by_admission_type": by(d, "admission_type"),
            "note": "These are observed readmission statistics from the dataset, not machine-learning predictions."}

@router.get("/api/analytics/satisfaction")
def satisfaction(d: pd.DataFrame = Depends(flt)):
    if d.empty: return {"empty": True}
    s = d.patient_satisfaction.dropna(); dist = s.round().astype(int).value_counts().sort_index()
    return {"overall": r2(s.mean()), "rated": int(len(s)), "missing": int(d.patient_satisfaction.isna().sum()), "distribution": [{"score": str(int(k)), "count": int(v)} for k, v in dist.items()],
            "by_department": by(d, "department"), "by_discharge": by(d, "discharge_status"), "by_admission_type": by(d, "admission_type"), "note": "Missing ratings are excluded from averages, never treated as zero."}

@router.get("/api/dataset/rows")
def rows(offset: int=0, limit: int=15, search: str="", sort: str="admission_date", desc: bool=True, d: pd.DataFrame = Depends(flt)):
    if sort not in d.columns: raise HTTPException(400, "Unknown sort column")
    if search: m = d[["department","diagnosis","gender","insurance_type","admission_type","discharge_status"]].apply(lambda c: c.str.contains(search, case=False)).any(axis=1); d = d[m]
    t = d.sort_values(sort, ascending=not desc).iloc[offset:offset+min(limit, 100)][["admission_id","patient_id","admission_date","department","diagnosis","age","gender","insurance_type","admission_type","length_of_stay_days","billing_amount","discharge_status","is_readmission_30d","patient_satisfaction"]].copy()
    t["patient_id"] = t.patient_id.str[:2] + "•••" + t.patient_id.str[-2:]; t["admission_id"] = "ADM•••" + t.admission_id.str[-3:]; t["admission_date"] = t.admission_date.dt.strftime("%Y-%m-%d")
    return {"total": len(d), "rows": js(t)}
