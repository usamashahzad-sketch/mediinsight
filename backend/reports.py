"""PDF and image reports generated from live results."""
import io
from datetime import datetime
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
import ml
from analytics import flt, by, overview
import pandas as pd

router = APIRouter(); ST = getSampleStyleSheet()
DISC = "This platform is designed for educational and analytical purposes only. Predictions are experimental model estimates and must not be used as medical diagnoses, treatment recommendations, or replacements for qualified healthcare professionals."

def cm_png(r):
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=140); m = np.array(r["confusion_matrix"]); ax.imshow(m, cmap="Greens")
    for (i, j), v in np.ndenumerate(m): ax.text(j, i, int(v), ha="center", va="center", fontsize=11, color="#222")
    ax.set_xticks(range(len(r["classes"]))); ax.set_yticks(range(len(r["classes"]))); ax.set_xticklabels(r["classes"], rotation=30, ha="right", fontsize=8); ax.set_yticklabels(r["classes"], fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{r['label']} — {r['task']}", fontsize=10); fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig); return b.getvalue()

@router.get("/api/reports/confusion-matrix")
def cm_image(model: str, task: str="readmission"):
    r = ml.RES.get((task, model))
    if not r or "confusion_matrix" not in r: raise HTTPException(404, "Train this classification model first")
    return Response(cm_png(r), media_type="image/png", headers={"Content-Disposition": f"attachment; filename=confusion_{task}_{model}.png"})

def table(rows, widths=None):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e6f2ee")),("FONTSIZE",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),.25,colors.HexColor("#cfd5d2")),("ALIGN",(1,1),(-1,-1),"RIGHT"),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold")])); return t

def build(story): 
    b = io.BytesIO(); SimpleDocTemplate(b, pagesize=A4, leftMargin=2*cm, rightMargin=2*cm, topMargin=1.8*cm, bottomMargin=1.8*cm, title="MediInsight report").build(story); return b.getvalue()

@router.get("/api/reports/pdf")
def pdf(kind: str="evaluation", task: str="readmission", d: pd.DataFrame = Depends(flt)):
    S = [Paragraph("MediInsight — " + ("Model Evaluation Report" if kind == "evaluation" else "Hospital Analytics Report"), ST["Title"]),
         Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M} · Presented by Husna Tariq · Source: public hospital admissions dataset (13,266 rows). Patient identifiers are not included.", ST["Normal"]), Spacer(1, 8)]
    if kind == "evaluation":
        c = ml.comparison(task)
        if not c["ranking"]: raise HTTPException(409, "No trained models for this task yet. Train models first.")
        clf = ml.is_clf(task); cols = ["f1","recall","precision","accuracy","roc_auc","pr_auc"] if clf else ["rmse","mae","r2"]
        S += [Paragraph(f"Task: {task} ({ml.TASKS[task]['type'].replace('_',' ')}) · target {ml.TASKS[task]['target']}", ST["Heading3"]), Paragraph(f"Prediction time: {ml.TASKS[task]['prediction_time']}. Excluded to prevent leakage: {', '.join(ml.TASKS[task]['excluded'])}.", ST["Normal"]), Spacer(1, 6)]
        S.append(table([["Model"] + [x.upper() for x in cols] + ["Train s"]] + [[r["label"]] + [r.get(x, "") if r.get(x) is not None else "n/a" for x in cols] + [r["train_time_s"]] for r in c["ranking"]]))
        S += [Spacer(1, 8), Paragraph(c["recommendation"], ST["Normal"])]
        best = ml.RES[(task, c["ranking"][0]["model"])]
        if clf and "confusion_matrix" in best: S += [Spacer(1, 8), Paragraph(f"Confusion matrix — {best['label']} (test split: {best['split']})", ST["Heading3"]), Image(io.BytesIO(cm_png(best)), width=9*cm, height=7.7*cm)]
        for w in best.get("warnings", []): S.append(Paragraph("Warning: " + w, ST["Normal"]))
    else:
        o = overview(d)
        if o.get("empty"): raise HTTPException(409, "Current filters match no admissions")
        S.append(table([["Metric", "Value"]] + [[k.replace("_", " "), f"{v:,}" if isinstance(v, (int, float)) else v] for k, v in o.items()], [7*cm, 6*cm])); S.append(Spacer(1, 8))
        dep = by(d, "department"); S.append(table([["Department", "Admissions", "Avg LOS", "Avg billing", "Readmit %", "Satisf."]] + [[x["name"], x["admissions"], x["avg_los"], f"{x['avg_billing']:,.0f}", x["readmission_rate"], x["satisfaction"] or "n/a"] for x in dep]))
        m = d.set_index("admission_date").resample("MS").size(); fig, ax = plt.subplots(figsize=(7, 2.6), dpi=130); ax.plot(m.index, m.values, color="#1f8f78"); ax.fill_between(m.index, m.values, alpha=.15, color="#1f8f78"); ax.set_title("Monthly admissions (filtered)", fontsize=10); fig.tight_layout(); b = io.BytesIO(); fig.savefig(b, format="png"); plt.close(fig)
        S += [Spacer(1, 8), Image(io.BytesIO(b.getvalue()), width=16*cm, height=5.9*cm)]
    S += [Spacer(1, 10), Paragraph(DISC, ST["Italic"])]
    return Response(build(S), media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=mediinsight_{kind}.pdf"})
