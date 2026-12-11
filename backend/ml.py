"""MediInsight ML engine: classification (20), regression (10), unsupervised (3), explain, fairness, simulator, reports."""
import threading, time, uuid, json, io, warnings
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, joblib
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, classification_report, mean_absolute_error, mean_squared_error, r2_score, silhouette_score, davies_bouldin_score, calinski_harabasz_score)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import *
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import *
from sklearn.svm import SVC, LinearSVC, SVR
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from main import DF, TASKS
warnings.filterwarnings("ignore")
router = APIRouter(); RS = 42
SAVE = Path(__file__).parent / "saved_models"; SAVE.mkdir(exist_ok=True)
NUM = {"age","month","dayofweek","is_weekend","length_of_stay_days","billing_amount"}
CLF_TASKS = ["readmission","discharge"]; REG_TASKS = ["length_of_stay","billing"]

# name: (label, category, description, factory, preprocessing)
def C(label, desc, fac, prep="scaled", cat="Supervised"): return (label, cat, desc, fac, prep)
CLF = {
 "logistic_regression": C("Logistic Regression","Linear probabilistic classifier; interpretable baseline.",lambda b: LogisticRegression(max_iter=1000,class_weight="balanced")),
 "linear_regression": C("Linear Regression (adapted)","Least-squares regression thresholded at 0.5. An adapted baseline, not a standard classifier. Binary only.",lambda b: LinearRegression()),
 "knn": C("K-Nearest Neighbors","Votes among the 25 closest admissions.",lambda b: KNeighborsClassifier(25,n_jobs=-1)),
 "decision_tree": C("Decision Tree","Depth-limited rule tree.",lambda b: DecisionTreeClassifier(max_depth=6,class_weight="balanced",random_state=RS),"tree"),
 "random_forest": C("Random Forest","Bagged decision trees.",lambda b: RandomForestClassifier(150,max_depth=10,class_weight="balanced_subsample",n_jobs=-1,random_state=RS),"tree"),
 "extra_trees": C("Extra Trees","Randomised split trees.",lambda b: ExtraTreesClassifier(150,max_depth=12,class_weight="balanced",n_jobs=-1,random_state=RS),"tree"),
 "gradient_boosting": C("Gradient Boosting","Sequential boosted shallow trees.",lambda b: GradientBoostingClassifier(random_state=RS),"tree"),
 "hist_gradient_boosting": C("HistGradientBoosting","Fast histogram-based boosting.",lambda b: HistGradientBoostingClassifier(class_weight="balanced",random_state=RS),"tree"),
 "adaboost": C("AdaBoost","Boosting of weak learners.",lambda b: AdaBoostClassifier(random_state=RS),"tree"),
 "svm_rbf": C("SVM (RBF)","Kernel SVM; uses decision scores for ROC.",lambda b: SVC(class_weight="balanced",random_state=RS,cache_size=1000)),
 "linear_svc": C("Linear SVC","Linear max-margin classifier.",lambda b: LinearSVC(class_weight="balanced",random_state=RS)),
 "gaussian_nb": C("Gaussian Naive Bayes","Assumes Gaussian features, independence.",lambda b: GaussianNB()),
 "bernoulli_nb": C("Bernoulli Naive Bayes","Binary-feature NB (inputs min-max scaled and binarised).",lambda b: BernoulliNB(binarize=0.5),"nonneg"),
 "multinomial_nb": C("Multinomial Naive Bayes","Needs non-negative inputs, so min-max scaling is used.",lambda b: MultinomialNB(),"nonneg"),
 "lda": C("Linear Discriminant Analysis","Gaussian classes with shared covariance.",lambda b: LinearDiscriminantAnalysis()),
 "qda": C("Quadratic Discriminant Analysis","Per-class covariance (regularised).",lambda b: QuadraticDiscriminantAnalysis(reg_param=0.5)),
 "mlp": C("Multi-Layer Perceptron","Two hidden layers (64, 32), early stopping.",lambda b: MLPClassifier((64,32),max_iter=200,early_stopping=True,random_state=RS)),
 "sgd": C("SGD Classifier","Log-loss linear model trained by SGD.",lambda b: SGDClassifier(loss="log_loss",class_weight="balanced",random_state=RS)),
 "ridge": C("Ridge Classifier","L2-regularised least-squares classifier.",lambda b: RidgeClassifier(class_weight="balanced")),
 "xgboost": C("XGBoost","Regularised gradient-boosted trees.",lambda b: XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.08,eval_metric="logloss",n_jobs=4,random_state=RS,**({"scale_pos_weight":b} if b else {})),"tree"),
}
REG = {
 "linear_regression": C("Linear Regression","OLS baseline.",lambda b: LinearRegression()),
 "ridge": C("Ridge Regression","L2-regularised.",lambda b: Ridge(1.0)),
 "lasso": C("Lasso Regression","L1-regularised.",lambda b: Lasso(0.01)),
 "elasticnet": C("ElasticNet","L1+L2.",lambda b: ElasticNet(0.01,l1_ratio=.5)),
 "decision_tree": C("Decision Tree Regressor","Depth-limited tree.",lambda b: DecisionTreeRegressor(max_depth=8,random_state=RS),"tree"),
 "random_forest": C("Random Forest Regressor","Bagged trees.",lambda b: RandomForestRegressor(150,max_depth=12,n_jobs=-1,random_state=RS),"tree"),
 "extra_trees": C("Extra Trees Regressor","Randomised trees.",lambda b: ExtraTreesRegressor(150,max_depth=14,n_jobs=-1,random_state=RS),"tree"),
 "gradient_boosting": C("Gradient Boosting Regressor","Boosted trees.",lambda b: GradientBoostingRegressor(random_state=RS),"tree"),
 "svr": C("Support Vector Regression","RBF kernel SVR (target standardised).",lambda b: TransformedTargetRegressor(SVR(C=3),transformer=StandardScaler())),
 "knn": C("KNN Regressor","Averages 25 neighbours.",lambda b: KNeighborsRegressor(25,n_jobs=-1)),
}
UNSUP = {"kmeans":("K-Means","Centroid clustering; k chosen by silhouette (2–6)."),
         "agglomerative":("Agglomerative (Ward)","Hierarchical clustering on a 4,000-row random sample (O(n²) memory)."),
         "dbscan":("DBSCAN","Density clustering; noise points labelled -1.")}

def registry(task): return CLF if task in CLF_TASKS else REG if task in REG_TASKS else None
def is_clf(task): return task in CLF_TASKS

def build_prep(kind, feats):
    cat=[c for c in feats if c not in NUM]; num=[c for c in feats if c in NUM]
    sc = {"scaled":StandardScaler(),"nonneg":MinMaxScaler(),"tree":"passthrough"}[kind]
    ntf = Pipeline([("i",SimpleImputer(strategy="median")),("s",sc)])
    return ColumnTransformer([("n",ntf,num),("c",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat)])

SPL = {}; LOCK = threading.Lock()
def split(task, mode="group"):
    with LOCK:
        if (task,mode) in SPL: return SPL[(task,mode)]
        cfg=TASKS[task]; X=DF[cfg["features"]]; y=DF[cfg["target"]]; g=DF.patient_id
        if mode=="time":
            cut=pd.Timestamp("2025-07-01"); tr=np.where(DF.admission_date<cut)[0]; te=np.where(DF.admission_date>=cut)[0]
        elif is_clf(task):
            tr,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=RS).split(X,y,g))
        else:
            tr,te=next(GroupShuffleSplit(1,test_size=.2,random_state=RS).split(X,y,g))
        SPL[(task,mode)]=(tr,te); return tr,te

RES = {}; MODELS = {}; HIST = []; JOBS = {}
def thin(a,n=60): a=np.asarray(a); return a if len(a)<=n else a[np.linspace(0,len(a)-1,n).astype(int)]

def train_one(task, name, mode="group"):
    reg = registry(task)
    if name not in reg: raise KeyError(name)
    label,cat,desc,fac,prep = reg[name]; cfg=TASKS[task]; feats=cfg["features"]
    tr,te = split(task,mode); X=DF[feats]; ytr_raw=DF[cfg["target"]].iloc[tr]; yte_raw=DF[cfg["target"]].iloc[te]
    out = {"task":task,"model":name,"label":label,"description":desc,"category":cat,"split":mode,"n_train":len(tr),"n_test":len(te),"features":feats,
           "excluded":cfg["excluded"],"prediction_time":cfg["prediction_time"],"trained_at":datetime.now().isoformat(timespec="seconds")}
    if is_clf(task):
        le=LabelEncoder().fit(DF[cfg["target"]].astype(int if cfg["type"]=="binary_classification" else str)); ytr=le.transform(ytr_raw.astype(le.classes_.dtype)); yte=le.transform(yte_raw.astype(le.classes_.dtype))
        binary=len(le.classes_)==2
        if name=="linear_regression" and not binary: raise ValueError("Adapted Linear Regression applies to binary targets only")
        spw=float((ytr==0).sum()/max(1,(ytr==1).sum())) if binary else None
        pipe=Pipeline([("p",build_prep(prep,feats)),("m",fac(spw))])
        t=time.time(); pipe.fit(X.iloc[tr],ytr); out["train_time_s"]=round(time.time()-t,3)
        t=time.time()
        if name=="linear_regression": s=pipe.predict(X.iloc[te]); pred=(s>=.5).astype(int)
        else:
            pred=pipe.predict(X.iloc[te]); m=pipe.named_steps["m"]
            s=pipe.predict_proba(X.iloc[te]) if hasattr(m,"predict_proba") else pipe.decision_function(X.iloc[te]) if hasattr(m,"decision_function") else None
        out["predict_time_s"]=round(time.time()-t,3)
        avg="binary" if binary else "weighted"; kw=dict(average=avg,zero_division=0)
        out["metrics"]={"accuracy":accuracy_score(yte,pred),"precision":precision_score(yte,pred,**kw),"recall":recall_score(yte,pred,**kw),"f1":f1_score(yte,pred,**kw),
                        "average":avg}
        out["classes"]=[str(c) for c in le.classes_]; out["confusion_matrix"]=confusion_matrix(yte,pred).tolist()
        out["report"]=classification_report(yte,pred,target_names=out["classes"],output_dict=True,zero_division=0)
        out["class_distribution_test"]={out["classes"][i]:int((yte==i).sum()) for i in range(len(le.classes_))}
        try:
            if s is None: raise ValueError
            if binary:
                sc=s if s.ndim==1 else s[:,1]; out["metrics"]["roc_auc"]=roc_auc_score(yte,sc); out["metrics"]["pr_auc"]=average_precision_score(yte,sc)
                f,t_,_=roc_curve(yte,sc); p,r,_=precision_recall_curve(yte,sc); i=np.linspace(0,len(f)-1,min(60,len(f))).astype(int); j=np.linspace(0,len(p)-1,min(60,len(p))).astype(int)
                out["roc_curve"]=[{"x":round(float(f[k]),4),"y":round(float(t_[k]),4)} for k in i]; out["pr_curve"]=[{"x":round(float(r[k]),4),"y":round(float(p[k]),4)} for k in j]
            elif s.ndim==2: out["metrics"]["roc_auc"]=roc_auc_score(yte,s,multi_class="ovr",average="weighted",labels=range(len(le.classes_)))
        except Exception: out["metrics"]["roc_auc"]=None
        if out["train_time_s"]<6:
            try: out["metrics"]["cv_f1_3fold"]=float(cross_val_score(Pipeline([("p",build_prep(prep,feats)),("m",fac(spw))]),X.iloc[tr],ytr,
                    cv=StratifiedGroupKFold(3,shuffle=True,random_state=RS),groups=DF.patient_id.iloc[tr],scoring="f1" if binary else "f1_weighted").mean())
            except Exception: pass
        else: out["cv_note"]="3-fold CV skipped: training exceeded 6 s"
        warn=[]; mc=min(out["class_distribution_test"].values())
        if mc<50: warn.append(f"Smallest test class has only {mc} samples; metrics for it are unreliable.")
        if binary and (yte==1).mean()<.2: warn.append(f"Imbalanced target ({(yte==1).mean()*100:.1f}% positive): prefer recall, F1 and PR-AUC over accuracy.")
        if name=="linear_regression": warn.append("Adapted regression baseline; a 0.5 cut-off on an imbalanced target rarely predicts the minority class.")
        if binary and out["metrics"]["recall"]==0: warn.append("Predicts no positive cases at the default 0.5/zero threshold, so precision, recall and F1 are 0. Judge it by ROC-AUC and PR-AUC, or tune the threshold on validation data.")
        out["warnings"]=warn; out["_pred"]=pred.tolist(); out["_score"]=(None if s is None else (s if s.ndim==1 else s[:,1] if binary else s.max(1)).tolist()); out["_yte"]=yte.tolist(); out["_binary"]=binary
        pipe.le_=le
    else:
        ytr,yte=ytr_raw.values,yte_raw.values; pipe=Pipeline([("p",build_prep(prep,feats)),("m",fac(None))])
        t=time.time(); pipe.fit(X.iloc[tr],ytr); out["train_time_s"]=round(time.time()-t,3); t=time.time(); pred=pipe.predict(X.iloc[te]); out["predict_time_s"]=round(time.time()-t,3)
        out["metrics"]={"mae":mean_absolute_error(yte,pred),"mse":mean_squared_error(yte,pred),"rmse":mean_squared_error(yte,pred)**.5,"r2":r2_score(yte,pred)}
        k=np.random.RandomState(RS).choice(len(te),min(400,len(te)),replace=False)
        out["actual_vs_pred"]=[{"x":round(float(yte[i]),2),"y":round(float(pred[i]),2)} for i in k]; out["residuals"]=[{"x":round(float(pred[i]),2),"y":round(float(yte[i]-pred[i]),2)} for i in k]
        out["warnings"]=["R² near 0 means features available at prediction time explain little variance."] if out["metrics"]["r2"]<.1 else []
    out["metrics"]={k:(v if isinstance(v,str) else None if v is None or pd.isna(v) else round(float(v),4)) for k,v in out["metrics"].items()}
    MODELS[(task,name)]=pipe; joblib.dump(pipe,SAVE/f"{task}__{name}.joblib")
    RES[(task,name)]=out
    HIST.append({k:out[k] for k in ("task","model","label","split","trained_at","metrics","train_time_s")}|{"status":"completed","params":str(pipe.named_steps["m"].get_params())[:300]})
    persist(); return out

def public(o): return {k:v for k,v in o.items() if not k.startswith("_")}

def run_job(job, task, names, mode):
    for it in job["items"]:
        if job["cancel"]: it["status"]="cancelled"; continue
        it["status"]="running"; job["current"]=it["name"]
        try: r=train_one(task,it["name"],mode); it["status"]="completed"; it["metrics"]=r["metrics"]
        except Exception as e:
            it["status"]="failed"; it["error"]=str(e)[:200]
            HIST.append({"task":task,"model":it["name"],"label":it["name"],"split":mode,"trained_at":datetime.now().isoformat(timespec="seconds"),"metrics":{},"train_time_s":None,"status":"failed","params":str(e)[:200]})
        job["done"]=sum(i["status"] in("completed","failed","cancelled") for i in job["items"]); job["pct"]=round(job["done"]/len(job["items"])*100)
    job["status"]="cancelled" if job["cancel"] else "finished"; job["current"]=None; persist()

def start(task,names,mode):
    if registry(task) is None: raise HTTPException(400,f"Unknown task '{task}'")
    jid=uuid.uuid4().hex[:8]; job={"id":jid,"task":task,"status":"running","pct":0,"done":0,"current":None,"cancel":False,"items":[{"name":n,"status":"pending"} for n in names]}
    JOBS[jid]=job; threading.Thread(target=run_job,args=(job,task,names,mode),daemon=True).start(); return job

@router.get("/api/models")
def list_models(task: str="readmission", split: str="group"):
    reg=registry(task)
    if reg is None: raise HTTPException(400,"Unknown task")
    return {"task":task,"config":TASKS[task],"models":[{"name":n,"label":v[0],"category":v[1],"description":v[2],"preprocessing":v[4],
        "status":"trained" if (task,n) in RES else "not trained","metrics":RES[(task,n)]["metrics"] if (task,n) in RES else None} for n,v in reg.items()]}

@router.post("/api/models/train-all")
def train_all(task: str="readmission", split: str="group"):
    return start(task,list(registry(task)),split) if registry(task) else (_ for _ in ()).throw(HTTPException(400,"Unknown task"))

@router.post("/api/models/{name}/train")
def train_single(name: str, task: str="readmission", split: str="group"):
    reg=registry(task)
    if reg is None or name not in reg: raise HTTPException(404,"Unknown task or model")
    return start(task,[name],split)

@router.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS: raise HTTPException(404,"Job not found")
    return JOBS[jid]

@router.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    if jid not in JOBS: raise HTTPException(404,"Job not found")
    JOBS[jid]["cancel"]=True; return {"ok":True}

@router.get("/api/models/comparison")
def comparison(task: str="readmission", metric: str|None=None):
    rows=[{"model":n,"label":registry(task)[n][0],**r["metrics"],"train_time_s":r["train_time_s"],"predict_time_s":r["predict_time_s"]} for (t,n),r in RES.items() if t==task]
    metric=metric or ("f1" if is_clf(task) else "rmse"); asc=metric in("mae","mse","rmse","train_time_s","predict_time_s")
    ranked=sorted([r for r in rows if r.get(metric) is not None],key=lambda r:r[metric],reverse=not asc)
    rec=None
    if ranked:
        b=ranked[0]; rec=(f"{b['label']} ranks first on {metric} ({b[metric]}) among {len(ranked)} trained models on this split. "
          "This is one metric on one hold-out split, so it does not make the model universally best; check recall, PR-AUC and subgroup behaviour before relying on it.")
        if task=="readmission": rec+=" For readmission, recall or F1 is usually more relevant than accuracy because only ~10% of admissions are readmitted."
    return {"task":task,"metric":metric,"ranking":ranked,"all":rows,"recommendation":rec}

@router.get("/api/models/{name}/results")
def results(name: str, task: str="readmission"):
    if (task,name) not in RES: raise HTTPException(404,"Model not trained for this task yet")
    return public(RES[(task,name)])

@router.get("/api/training-history")
def history(): return HIST[::-1]

@router.get("/api/dataset/options")
def options():
    return {c:sorted(DF[c].unique().tolist()) for c in ["gender","department","diagnosis","insurance_type","admission_type"]}|{"age":[int(DF.age.min()),int(DF.age.max())]}

def risk(p,lo,hi): return "Low Risk" if p<lo else "High Risk" if p>=hi else "Medium Risk"

@router.post("/api/simulator/what-if")
def what_if(body: dict):
    m=body.get("model","logistic_regression"); key=("readmission",m)
    if key not in MODELS: raise HTTPException(409,"Train this readmission model first (Classification page).")
    x=pd.DataFrame([{"month":6,"dayofweek":2,"is_weekend":0}|body["inputs"]])[TASKS["readmission"]["features"]]; pipe=MODELS[key]; mm=pipe.named_steps["m"]
    lo,hi=body.get("low",.3),body.get("high",.6)
    if m=="linear_regression": p=float(np.clip(pipe.predict(x)[0],0,1)); kind="clipped regression output"
    elif hasattr(mm,"predict_proba"): p=float(pipe.predict_proba(x)[0,1]); kind="probability"
    else: return {"model":m,"probability":None,"note":"This model has no probabilities; decision score "+str(round(float(pipe.decision_function(x)[0]),3)),"predicted_class":int(pipe.predict(x)[0])}
    return {"model":m,"probability":round(p,4),"score_type":kind,"risk":risk(p,lo,hi),"predicted_class":int(p>=.5),
            "disclaimer":"Experimental model estimate, not a medical diagnosis. Class-weighted training inflates probabilities; treat risk bands as relative."}

@router.get("/api/risk/stratification")
def stratify(model: str="logistic_regression", low: float=.3, high: float=.6):
    r=RES.get(("readmission",model))
    if not r or r["_score"] is None or ("readmission",model) not in MODELS or not hasattr(MODELS[("readmission",model)].named_steps["m"],"predict_proba"): raise HTTPException(409,"Needs a trained readmission model with probabilities")
    s=np.array(r["_score"]); y=np.array(r["_yte"]); b=np.array([risk(v,low,high) for v in s]); out=[]
    for k in ("Low Risk","Medium Risk","High Risk"):
        mk=b==k; out.append({"band":k,"patients":int(mk.sum()),"actual_readmission_rate":round(float(y[mk].mean()*100),2) if mk.any() else None})
    return {"model":model,"low":low,"high":high,"bands":out,"note":"Held-out test set. Bands are model outputs, not clinical assessments."}

@router.get("/api/explain/{name}")
def explain(name: str, task: str="readmission"):
    if (task,name) not in MODELS: raise HTTPException(404,"Train the model first")
    pipe=MODELS[(task,name)]; tr,te=split(task,RES[(task,name)]["split"]); cfg=TASKS[task]; X=DF[cfg["features"]].iloc[te]; y=DF[cfg["target"]].iloc[te]
    idx=np.random.RandomState(RS).choice(len(X),min(2000,len(X)),replace=False); X=X.iloc[idx]; y=y.iloc[idx]
    if is_clf(task): y=pipe.le_.transform(y.astype(pipe.le_.classes_.dtype)); sc="f1" if len(pipe.le_.classes_)==2 else "f1_weighted"
    else: sc="neg_root_mean_squared_error"
    if name=="linear_regression" and is_clf(task): raise HTTPException(400,"Permutation importance not provided for the adapted baseline")
    pi=permutation_importance(pipe,X,y,scoring=sc,n_repeats=3,random_state=RS,n_jobs=1)
    return {"method":"Permutation importance on held-out data","scoring":sc,"features":sorted([{"feature":f,"importance":round(float(m),5),"std":round(float(s),5)} for f,m,s in zip(X.columns,pi.importances_mean,pi.importances_std)],key=lambda d:-d["importance"]),
            "unsupported":"SHAP and per-prediction attributions are not implemented; only global permutation importance is shown. Direction of effect is not available from this method."}

@router.get("/api/fairness/{name}")
def fairness(name: str, task: str="readmission"):
    r=RES.get((task,name))
    if not r or not r["_binary"]: raise HTTPException(404,"Needs a trained binary classification model")
    te=split(task,r["split"])[1]; d=DF.iloc[te].copy(); d["y"]=r["_yte"]; d["p"]=r["_pred"]
    d["age_group"]=pd.cut(d.age,[-1,17,39,59,74,200],labels=["0-17","18-39","40-59","60-74","75+"]).astype(str); out=[]
    for col in ("gender","age_group","insurance_type"):
        for g,x in d.groupby(col):
            n=len(x); pos=int(x.y.sum())
            out.append({"attribute":col,"group":g,"n":n,"positives":pos,"recall":round(recall_score(x.y,x.p,zero_division=0),3),"precision":round(precision_score(x.y,x.p,zero_division=0),3),
              "f1":round(f1_score(x.y,x.p,zero_division=0),3),"flagged_rate":round(float(x.p.mean()),3),"warning":"Insufficient samples" if n<100 or pos<20 else None})
    return {"model":name,"groups":out,"note":"Similar metrics across groups do not establish fairness; this is descriptive only."}

# ---- Unsupervised
UR = {}
def ufeat():
    d=DF[["age","length_of_stay_days","billing_amount","is_readmission_30d","patient_satisfaction"]].copy(); d["is_readmission_30d"]=d.is_readmission_30d.astype(int)
    d["patient_satisfaction"]=d.patient_satisfaction.fillna(d.patient_satisfaction.median()); return d, StandardScaler().fit_transform(d)
LAB={"billing":("High-cost admissions","Low-cost admissions"),"length_of_stay_days":("Longer-stay admissions","Short-stay admissions"),"is_readmission_30d":("Readmission-related profile",None),
     "age":("Older patients","Younger patients"),"patient_satisfaction":("Higher-satisfaction group","Lower-satisfaction group")}
def train_unsup(name):
    d,Z=ufeat(); rs=np.random.RandomState(RS); t=time.time(); info={}
    if name=="kmeans":
        sub=rs.choice(len(Z),3000,replace=False); best=max(range(2,7),key=lambda k:silhouette_score(Z[sub],KMeans(k,n_init=5,random_state=RS).fit_predict(Z[sub])))
        lab=KMeans(best,n_init=10,random_state=RS).fit_predict(Z); info["chosen_k"]=best
    elif name=="agglomerative":
        sub=rs.choice(len(Z),4000,replace=False); lab=np.full(len(Z),-9); lab[sub]=AgglomerativeClustering(4).fit_predict(Z[sub]); d=d.iloc[sub]; Z=Z[sub]; lab=lab[sub]; info["sampled_rows"]=4000
    else: lab=DBSCAN(eps=1.0,min_samples=20).fit_predict(Z)
    ok=lab!=-1; k=len(set(lab[ok])); m={}
    if k>=2:
        s=rs.choice(ok.sum(),min(4000,ok.sum()),replace=False); Zs,Ls=Z[ok][s],lab[ok][s]
        m={"silhouette":silhouette_score(Zs,Ls),"davies_bouldin":davies_bouldin_score(Zs,Ls),"calinski_harabasz":calinski_harabasz_score(Zs,Ls)}
    prof=[]; z=pd.DataFrame(Z,columns=["age","length_of_stay_days","billing","is_readmission_30d","patient_satisfaction"],index=d.index); z["c"]=lab; zm=z.groupby("c").mean()
    dd=d.assign(c=lab,billing_amount=d.billing_amount)
    for c,g in dd.groupby("c"):
        zz=zm.loc[c]; f=zz.abs().idxmax(); nm="Noise / outliers" if c==-1 else "Typical admissions" if zz.abs().max()<.35 else (LAB[f][0] if zz[f]>0 else (LAB[f][1] or LAB[f][0]+" (low)"))
        prof.append({"cluster":int(c),"segment":nm,"size":len(g),"share_pct":round(len(g)/len(dd)*100,1),"avg_age":round(g.age.mean(),1),"avg_los":round(g.length_of_stay_days.mean(),2),
                     "avg_billing":round(g.billing_amount.mean()),"readmission_pct":round(g.is_readmission_30d.mean()*100,1),"avg_satisfaction":round(g.patient_satisfaction.mean(),2)})
    p=PCA(2,random_state=RS).fit(Z); pts=p.transform(Z); i=rs.choice(len(Z),min(700,len(Z)),replace=False)
    res={"model":name,"label":UNSUP[name][0],"category":"Unsupervised","n_clusters":k,"noise_points":int((~ok).sum()),"metrics":{a:round(float(b),4) for a,b in m.items()},"profiles":prof,
         "pca":[{"x":round(float(pts[j,0]),3),"y":round(float(pts[j,1]),3),"c":int(lab[j])} for j in i],"pca_variance":round(float(p.explained_variance_ratio_.sum()),3),
         "train_time_s":round(time.time()-t,3),"features":["age","length_of_stay_days","billing_amount","is_readmission_30d","patient_satisfaction"],"trained_at":datetime.now().isoformat(timespec="seconds"),**info,
         "note":"Cluster scores are not comparable to supervised accuracy. Segment names are auto-derived from each cluster's most distinctive standardised feature."}
    UR[name]=res; persist(); HIST.append({"task":"unsupervised","model":name,"label":UNSUP[name][0],"split":"n/a","trained_at":res["trained_at"],"metrics":res["metrics"],"train_time_s":res["train_time_s"],"status":"completed","params":str(info)}); return res

@router.get("/api/unsupervised/models")
def umodels(): return [{"name":n,"label":v[0],"description":v[1],"category":"Unsupervised","status":"trained" if n in UR else "not trained","n_clusters":UR[n]["n_clusters"] if n in UR else None} for n,v in UNSUP.items()]
@router.post("/api/unsupervised/train-all")
def utrain_all(): return [train_unsup(n)["model"] for n in UNSUP]
@router.post("/api/unsupervised/{name}/train")
def utrain(name: str):
    if name not in UNSUP: raise HTTPException(404,"Unknown model")
    return train_unsup(name)
@router.get("/api/unsupervised/{name}/results")
def uresults(name: str):
    if name not in UR: raise HTTPException(404,"Not trained yet")
    return UR[name]

@router.get("/api/reports/export")
def export(kind: str="comparison", task: str="readmission"):
    if kind=="clean": df=DF.drop(columns=["patient_id"])
    elif kind=="summary": df=DF.describe(include="all").T.reset_index()
    elif kind=="comparison": df=pd.DataFrame(comparison(task)["all"])
    else: raise HTTPException(400,"kind must be clean, summary or comparison")
    if df.empty: raise HTTPException(409,"Nothing to export yet. Train models first.")
    return Response(df.to_csv(index=False),media_type="text/csv",headers={"Content-Disposition":f"attachment; filename={kind}_{task}.csv"})


# ---- SHAP
import shap
STATE = SAVE/"state.joblib"; PLOCK = threading.Lock()
def persist():
    with PLOCK: joblib.dump({"RES":RES,"HIST":HIST,"UR":UR},STATE)
TREE={"decision_tree","random_forest","extra_trees","gradient_boosting","xgboost"}; LINEAR={"logistic_regression","sgd","linear_svc","ridge","lda","linear_regression","lasso","elasticnet"}
def orig(colname, feats):
    n=colname.split("__",1)[1]
    for f in sorted(feats,key=len,reverse=True):
        if n==f or n.startswith(f+"_"): return f
    return n
def shap_core(task,name,X):
    if (task,name) not in MODELS: raise HTTPException(404,"Train the model first")
    if task=="discharge": raise HTTPException(400,"SHAP is provided for binary and regression tasks only")
    if name not in TREE|LINEAR: raise HTTPException(400,"SHAP is not supported for this model type here (supported: tree models and linear models)")
    pipe=MODELS[(task,name)]; pre=pipe.named_steps["p"]; m=pipe.named_steps["m"]
    if name=="linear_regression" and is_clf(task): raise HTTPException(400,"Not provided for the adapted baseline")
    A=np.asarray(pre.transform(X),dtype=float); feats=TASKS[task]["features"]
    if name in TREE: ex=shap.TreeExplainer(m)
    else:
        tr=split(task,RES[(task,name)]["split"])[0]; bg=np.asarray(pre.transform(DF[feats].iloc[tr[:300]]),dtype=float); ex=shap.LinearExplainer(m,bg)
    sv=ex.shap_values(A); sv=sv[1] if isinstance(sv,list) else sv[:,:,1] if sv.ndim==3 else sv
    base=np.ravel(ex.expected_value); base=float(base[-1])
    cols=[orig(c,feats) for c in pre.get_feature_names_out()]; out=np.zeros((len(X),len(feats)))
    for j,c in enumerate(cols): out[:,feats.index(c)]+=sv[:,j]
    return out,base,feats
UNITS=lambda name,task:"raw model output (log-odds for linear/boosted models; probability for forests and trees)" if is_clf(task) else "target units"

@router.get("/api/explain/{name}/shap")
def shap_global(name: str, task: str="readmission"):
    tr,te=split(task,RES[(task,name)]["split"]) if (task,name) in RES else (None,None)
    if te is None: raise HTTPException(404,"Train the model first")
    idx=np.random.RandomState(RS).choice(te,min(500,len(te)),replace=False); X=DF[TASKS[task]["features"]].iloc[idx]
    try: v,base,feats=shap_core(task,name,X)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,f"SHAP failed for this model: {str(e)[:150]}")
    rows=[]
    for k,f in enumerate(feats):
        r={"feature":f,"mean_abs_shap":round(float(np.abs(v[:,k]).mean()),5),"mean_shap":round(float(v[:,k].mean()),5)}
        if f in NUM: c=np.corrcoef(X[f].astype(float),v[:,k])[0,1]; r["direction"]=None if np.isnan(c) else ("higher values raise the output" if c>.1 else "higher values lower the output" if c<-.1 else "no clear monotonic direction")
        else:
            g=pd.Series(v[:,k]).groupby(X[f].values).mean().sort_values(); r["categories"]=[{"value":a,"mean_shap":round(float(b),4)} for a,b in dict(list(g.head(2).items())+list(g.tail(2).items())).items()]
        rows.append(r)
    return {"model":name,"task":task,"base_value":round(base,4),"units":UNITS(name,task),"n_samples":len(X),"features":sorted(rows,key=lambda r:-r["mean_abs_shap"])}

@router.post("/api/explain/individual")
def shap_one(body: dict):
    task=body.get("task","readmission"); name=body.get("model","logistic_regression"); feats=TASKS[task]["features"]
    x=pd.DataFrame([{"month":6,"dayofweek":2,"is_weekend":0}|body["inputs"]])[feats]
    try: v,base,_=shap_core(task,name,x)
    except HTTPException: raise
    except Exception as e: raise HTTPException(400,f"SHAP failed: {str(e)[:150]}")
    c=sorted([{"feature":f,"value":str(x.iloc[0][f]),"contribution":round(float(v[0,k]),4)} for k,f in enumerate(feats)],key=lambda r:-abs(r["contribution"]))
    return {"model":name,"base_value":round(base,4),"output":round(base+float(v[0].sum()),4),"units":UNITS(name,task),"contributions":c,"note":"Positive contributions push the model output up (toward readmission / higher value) relative to the dataset-average baseline. These explain the model, not causes."}

# ---- restore saved state on startup
if STATE.exists():
    try:
        _d=joblib.load(STATE); RES.update(_d["RES"]); HIST.extend(_d["HIST"]); UR.update(_d["UR"])
        for (_t,_n) in list(RES): 
            _p=SAVE/f"{_t}__{_n}.joblib"
            if _p.exists(): MODELS[(_t,_n)]=joblib.load(_p)
    except Exception as _e: print("state restore failed:",_e)
