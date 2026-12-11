# MediInsight — Hospital Intelligence & ML Analytics
Academic project. Data: https://raw.githubusercontent.com/venkatsubbarao123/Hospital-patient-and-healthcare-analytics/main/data/hospital_admissions_data.csv
(13,266 real rows; a copy is bundled in backend/data and the URL is the fallback). No records are invented or duplicated.

## Run on Windows (two terminals)
Backend:
    cd backend
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    uvicorn main:app --port 8000
Frontend:
    cd frontend
    npm install
    npm run dev
Open http://localhost:5173 (API docs: http://localhost:8000/docs).

## What is implemented (all backed by real computation)
- **Data & quality:** loading from the source URL (bundled copy as fallback), transparent quality score, IQR outliers, invalid-value checks, masked records, per-task leakage-safe feature sets and documented prediction times.
- **Global filters** (date range, department, diagnosis, gender, age range, insurance, admission type, discharge status) drive every analytics page, the record explorer and the analytics PDF.
- **Analytics pages:** Executive Overview, Hospital Analytics (departments, discharge outcomes, satisfaction), Admission Trends (daily/weekly/monthly, department trends, weekday, peaks), Financial (incl. 95th-percentile high-cost admissions), Readmission (observed rates, clearly separate from predictions), Dataset Explorer (search, sort, paging), Data Quality.
- **Classification:** 20 models for 30-day readmission and discharge outcome. Real background jobs with live progress and cancel, single-model training, accuracy/precision/recall/F1/ROC-AUC/PR-AUC, grouped 3-fold CV when training is fast, confusion matrix, report, ROC/PR curves, timings and warnings.
- **Regression Lab:** 10 regressors for length of stay and billing (MAE/MSE/RMSE/R2, actual-vs-predicted, residuals).
- **Unsupervised & segmentation:** K-Means, Agglomerative (4,000-row sample), DBSCAN with silhouette/Davies-Bouldin/Calinski-Harabasz, PCA plot and data-derived segment names.
- **Explainability:** permutation importance, SHAP global impact with direction (tree and linear models), and per-prediction SHAP in the simulator. Unsupported models (e.g. HistGradientBoosting, SVM, KNN, MLP, naive Bayes) show an explicit message instead of a fake explanation.
- **Simulator & risk stratification** with configurable thresholds, **fairness/subgroup analysis** with sample-size warnings, **model comparison + recommendation**, **training history** (persisted to backend/saved_models/state.joblib and restored on restart).
- **Reports:** CSV (clean data, summary, comparisons), PDF evaluation reports per task, PDF analytics report (respects filters), confusion-matrix PNG.
- **Evaluation:** patient-grouped stratified hold-out or time-based split (test = on/after 2025-07-01); preprocessing fitted inside sklearn Pipelines on training data only; class weights where supported.

## Honest notes
- Readmission is hard to predict from admission-time features (best ROC-AUC about 0.76); admission_type dominates. Models without class weighting (LDA, QDA, KNN, MLP, adapted Linear Regression) predict almost no readmissions at the default threshold, so F1 = 0; judge them by ROC-AUC/PR-AUC. The app shows a warning for this.
- Class-weighted probabilities are inflated, so risk bands are relative, not calibrated.
- The discharge task has very small classes (e.g. 309 deceased); metrics for them are unreliable and flagged.
- SHAP is not computed for the multiclass discharge task.
- Unsupervised and Agglomerative segment names are automatic labels, not clinical categories.

Educational and analytical purposes only. Predictions are experimental model estimates, not medical advice.
