import { useContext, useEffect, useRef, useState } from "react";
import { FilterCtx } from "./lib";
import { motion } from "framer-motion";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, LineChart, Line, ScatterChart, Scatter, ZAxis, Cell } from "recharts";
import { Play, Square, Rocket, Download, AlertTriangle, CheckCircle2, Loader2, XCircle } from "lucide-react";

const get = (p: string) => fetch("/api" + p).then(async r => { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); });
const post = (p: string, b?: any) => fetch("/api" + p, { method: "POST", headers: { "Content-Type": "application/json" }, body: b ? JSON.stringify(b) : undefined }).then(async r => { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); });
const CL = ["#1f8f78", "#8b84c4", "#c7a86a", "#d97b66", "#5b9bd5", "#9aa0a6"];
const tip = { contentStyle: { borderRadius: 12, border: "none", boxShadow: "0 8px 24px rgba(0,0,0,.12)" } };
const Err = ({ m }: { m: string }) => m ? <div className="note"><AlertTriangle size={16} style={{ flex: "none" }} />{m}</div> : null;
const Tile = ({ k, v }: any) => <div className="tile"><small>{k}</small><b>{v ?? "n/a"}</b></div>;
const Sel = ({ v, set, opts }: { v: string; set: (s: string) => void; opts: [string, string][] }) => <select className="sel" value={v} onChange={e => set(e.target.value)}>{opts.map(([a, b]) => <option key={a} value={a}>{b}</option>)}</select>;
const Status = ({ s }: { s: string }) => { const I = s === "completed" || s === "trained" ? CheckCircle2 : s === "running" ? Loader2 : s === "failed" ? XCircle : null; return <span className={`st ${s.replace(" ", "")}`}>{I && <I size={12} className={s === "running" ? "spin" : ""} />}{s}</span>; };

function Results({ r, clf }: { r: any; clf: boolean }) {
  const m = r.metrics;
  return (<motion.div className="glass card" initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
    <h3>{r.label} <span className="tag">{r.category}</span> <span className="tag">{r.split === "time" ? "time-based split" : "patient-grouped split"}</span></h3>
    <p>Target: {r.task} · prediction time: {r.prediction_time} · train {r.n_train.toLocaleString()} / test {r.n_test.toLocaleString()} · trained in {r.train_time_s}s, predicted in {r.predict_time_s}s</p>
    {r.warnings.map((w: string) => <div className="note" key={w} style={{ marginBottom: 8 }}><AlertTriangle size={16} style={{ flex: "none" }} />{w}</div>)}
    <div className="tiles">{Object.entries(m).filter(([k]) => k !== "average").map(([k, v]) => <Tile key={k} k={k.replace(/_/g, " ").toUpperCase()} v={v as any} />)}</div>
    {r.cv_note && <p>{r.cv_note}</p>}
    {clf ? <div className="grid2" style={{ marginTop: 14 }}>
      <div><h3 style={{ fontSize: 13 }}>Confusion matrix (rows = actual)</h3><table><thead><tr><th></th>{r.classes.map((c: string) => <th key={c} className="n">pred {c}</th>)}</tr></thead>
        <tbody>{r.confusion_matrix.map((row: number[], i: number) => <tr key={i}><td>{r.classes[i]}</td>{row.map((v, j) => <td key={j} className="n" style={{ background: i === j ? "rgba(31,143,120,.15)" : "rgba(217,123,102,.1)", fontWeight: 600 }}>{v}</td>)}</tr>)}</tbody></table>
        <p style={{ marginTop: 8 }}>Test class counts: {Object.entries(r.class_distribution_test).map(([k, v]) => `${k}: ${v}`).join(" · ")}</p></div>
      {r.roc_curve ? <div><h3 style={{ fontSize: 13 }}>ROC &amp; precision-recall curves</h3><ResponsiveContainer width="100%" height={210}><LineChart><CartesianGrid stroke="rgba(0,0,0,.05)" /><XAxis dataKey="x" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} /><YAxis type="number" domain={[0, 1]} tick={{ fontSize: 10 }} width={30} /><Tooltip {...tip} />
        <Line data={r.roc_curve} dataKey="y" name="ROC" stroke="#1f8f78" dot={false} strokeWidth={2} /><Line data={r.pr_curve} dataKey="y" name="PR" stroke="#8b84c4" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div>
        : <div className="note">Curves are unavailable for this model or a multiclass target.</div>}</div>
    : <div className="grid2" style={{ marginTop: 14, gridTemplateColumns: "1fr 1fr" }}>
      <div><h3 style={{ fontSize: 13 }}>Actual vs predicted</h3><ResponsiveContainer width="100%" height={230}><ScatterChart><CartesianGrid stroke="rgba(0,0,0,.05)" /><XAxis dataKey="x" name="actual" tick={{ fontSize: 10 }} /><YAxis dataKey="y" name="predicted" tick={{ fontSize: 10 }} width={40} /><ZAxis range={[18, 18]} /><Tooltip {...tip} /><Scatter data={r.actual_vs_pred} fill="#1f8f78" fillOpacity={.55} /></ScatterChart></ResponsiveContainer></div>
      <div><h3 style={{ fontSize: 13 }}>Residuals vs predicted</h3><ResponsiveContainer width="100%" height={230}><ScatterChart><CartesianGrid stroke="rgba(0,0,0,.05)" /><XAxis dataKey="x" name="predicted" tick={{ fontSize: 10 }} /><YAxis dataKey="y" name="residual" tick={{ fontSize: 10 }} width={40} /><ZAxis range={[18, 18]} /><Tooltip {...tip} /><Scatter data={r.residuals} fill="#8b84c4" fillOpacity={.55} /></ScatterChart></ResponsiveContainer></div></div>}
    <p style={{ marginTop: 10 }}>Features used: {r.features.join(", ")} · Excluded to prevent leakage: {r.excluded.join(", ")}</p>
  </motion.div>);
}

export function TrainPage({ kind }: { kind: "clf" | "reg" }) {
  const clf = kind === "clf"; const tasks: [string, string][] = clf ? [["readmission", "30-day readmission (binary)"], ["discharge", "Discharge outcome (multiclass)"]] : [["length_of_stay", "Length of stay"], ["billing", "Billing amount"]];
  const [task, setTask] = useState(tasks[0][0]); const [split, setSplit] = useState("group"); const [d, setD] = useState<any>(null); const [job, setJob] = useState<any>(null); const [res, setRes] = useState<any>(null); const [err, setErr] = useState("");
  const timer = useRef<any>(null);
  const load = () => get(`/models?task=${task}`).then(setD).catch(e => setErr(String(e)));
  useEffect(() => { setRes(null); setJob(null); load(); return () => clearInterval(timer.current); }, [task]);
  const watch = (id: string, show?: string) => { clearInterval(timer.current); timer.current = setInterval(async () => { const j = await get(`/jobs/${id}`); setJob(j); if (j.status !== "running") { clearInterval(timer.current); load(); if (show && j.items[0].status === "completed") view(show); } }, 700); };
  const run = async (url: string, show?: string) => { setErr(""); try { const j = await post(url); setJob(j); watch(j.id, show); } catch (e) { setErr(String(e)); } };
  const view = (n: string) => get(`/models/${n}/results?task=${task}`).then(r => { setRes(r); setTimeout(() => document.getElementById("res")?.scrollIntoView({ behavior: "smooth" }), 80); }).catch(e => setErr(String(e)));
  const running = job?.status === "running"; const stat = (n: string) => job?.items.find((i: any) => i.name === n);
  return (<>
    <div className="glass card"><div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
      <Sel v={task} set={setTask} opts={tasks} /><Sel v={split} set={setSplit} opts={[["group", "Patient-grouped stratified split"], ["time", "Time-based split (test: after 2025-07-01)"]]} />
      <button className="btn pri" disabled={running} onClick={() => run(`/models/train-all?task=${task}&split=${split}`)}><Rocket size={15} />{clf ? "Train All 20 Classification Models" : "Train All 10 Regression Models"}</button>
      {running && <button className="btn" onClick={() => post(`/jobs/${job.id}/cancel`)}><Square size={14} />Cancel</button>}</div>
      {d && <p style={{ marginTop: 10 }}>Target <b>{d.config.target}</b> · {d.config.prediction_time} · excluded: {d.config.excluded.join(", ")}</p>}
      {job && <div style={{ marginTop: 6 }}><div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}><span>{job.status === "running" ? `Training: ${job.current ?? "…"}` : `Job ${job.status}`} · {job.done}/{job.items.length} done · {job.items.filter((i: any) => i.status === "failed").length} failed</span><b>{job.pct}%</b></div><div className="bar" style={{ height: 9 }}><i style={{ width: `${job.pct}%`, transition: "width .4s" }} /></div></div>}
      <Err m={err} /></div>
    <div className="cards">{d?.models.map((m: any) => { const s = stat(m.name); const st = s ? s.status : m.status; return (
      <motion.div key={m.name} className="glass mcard" whileHover={{ y: -3 }}><div style={{ display: "flex", justifyContent: "space-between", gap: 6 }}><b>{m.label}</b><Status s={st} /></div>
        <span className="tag" style={{ alignSelf: "flex-start" }}>{m.category} · {m.preprocessing}</span><p>{m.description}</p>
        {m.metrics && <small style={{ color: "#5b6068" }}>{clf ? `F1 ${m.metrics.f1} · Recall ${m.metrics.recall} · AUC ${m.metrics.roc_auc ?? "n/a"}` : `RMSE ${m.metrics.rmse} · R² ${m.metrics.r2}`}</small>}
        {s?.error && <small style={{ color: "#b3473e" }}>{s.error}</small>}
        <div style={{ display: "flex", gap: 8, marginTop: "auto" }}><button className="btn" disabled={running} onClick={() => run(`/models/${m.name}/train?task=${task}&split=${split}`, m.name)}><Play size={13} />Train</button>
          <button className="btn" disabled={m.status !== "trained"} onClick={() => view(m.name)}>View Results</button></div></motion.div>); })}</div>
    <div id="res">{res && <Results r={res} clf={clf} />}</div>
  </>);
}

export function Unsup() {
  const [ms, setMs] = useState<any[]>([]); const [r, setR] = useState<any>(null); const [busy, setBusy] = useState(""); const [err, setErr] = useState("");
  const load = () => get("/unsupervised/models").then(setMs); useEffect(() => { load(); }, []);
  const train = async (n: string) => { setBusy(n); setErr(""); try { if (n === "all") { await post("/unsupervised/train-all"); setR(await get("/unsupervised/kmeans/results")); } else { await post(`/unsupervised/${n}/train`); setR(await get(`/unsupervised/${n}/results`)); } await load(); } catch (e) { setErr(String(e)); } setBusy(""); };
  return (<>
    <div className="glass card"><button className="btn pri" disabled={!!busy} onClick={() => train("all")}>{busy === "all" ? <Loader2 size={15} className="spin" /> : <Rocket size={15} />}Train All Unsupervised Models</button>
      <p style={{ marginTop: 8 }}>Features: age, length of stay, billing, readmission flag, satisfaction (median-imputed) · standardised. Cluster scores are not comparable to supervised accuracy.</p><Err m={err} /></div>
    <div className="cards">{ms.map(m => <motion.div key={m.name} className="glass mcard" whileHover={{ y: -3 }}><div style={{ display: "flex", justifyContent: "space-between" }}><b>{m.label}</b><Status s={busy === m.name ? "running" : m.status} /></div><span className="tag" style={{ alignSelf: "flex-start" }}>Unsupervised</span><p>{m.description}</p>
      {m.n_clusters != null && <small>{m.n_clusters} clusters found</small>}<div style={{ display: "flex", gap: 8, marginTop: "auto" }}><button className="btn" disabled={!!busy} onClick={() => train(m.name)}><Play size={13} />Train</button><button className="btn" disabled={m.status !== "trained"} onClick={() => get(`/unsupervised/${m.name}/results`).then(setR)}>View Results</button></div></motion.div>)}</div>
    {r && <div className="glass card"><h3>{r.label} — {r.n_clusters} clusters{r.noise_points ? `, ${r.noise_points} noise points` : ""}</h3><p>{r.note}{r.chosen_k ? ` Chosen k = ${r.chosen_k}.` : ""}{r.sampled_rows ? ` Fitted on a ${r.sampled_rows}-row sample.` : ""}</p>
      <div className="tiles">{Object.entries(r.metrics).length ? Object.entries(r.metrics).map(([k, v]) => <Tile key={k} k={k.replace(/_/g, " ").toUpperCase()} v={v as any} />) : <Tile k="SCORES" v="undefined (<2 clusters)" />}<Tile k="PCA VARIANCE" v={`${(r.pca_variance * 100).toFixed(0)}%`} /></div>
      <div className="grid2" style={{ marginTop: 14, gridTemplateColumns: "1.2fr 1fr" }}><ResponsiveContainer width="100%" height={280}><ScatterChart><CartesianGrid stroke="rgba(0,0,0,.05)" /><XAxis dataKey="x" type="number" tick={{ fontSize: 10 }} name="PC1" /><YAxis dataKey="y" type="number" tick={{ fontSize: 10 }} width={30} name="PC2" /><ZAxis range={[22, 22]} /><Tooltip {...tip} />
        {[...new Set(r.pca.map((p: any) => p.c))].sort().map((c: any, i) => <Scatter key={c} name={`cluster ${c}`} data={r.pca.filter((p: any) => p.c === c)} fill={c === -1 ? "#c4c7cc" : CL[i % CL.length]} fillOpacity={.6} />)}</ScatterChart></ResponsiveContainer>
        <div className="scroll"><table><thead><tr><th>Segment</th><th className="n">Share</th></tr></thead><tbody>{r.profiles.map((p: any, i: number) => <tr key={p.cluster}><td><span className="dotc" style={{ background: p.cluster === -1 ? "#c4c7cc" : CL[i % CL.length] }} />{p.segment} <small>(#{p.cluster})</small></td><td className="n">{p.share_pct}%</td></tr>)}</tbody></table></div></div>
      <div className="scroll" style={{ marginTop: 12 }}><table><thead><tr><th>Cluster</th><th>Segment (data-derived)</th><th className="n">Size</th><th className="n">Age</th><th className="n">LOS</th><th className="n">Billing</th><th className="n">Readmit %</th><th className="n">Satisf.</th></tr></thead>
        <tbody>{r.profiles.map((p: any) => <tr key={p.cluster}><td>{p.cluster}</td><td>{p.segment}</td><td className="n">{p.size}</td><td className="n">{p.avg_age}</td><td className="n">{p.avg_los}</td><td className="n">{p.avg_billing.toLocaleString()}</td><td className="n">{p.readmission_pct}</td><td className="n">{p.avg_satisfaction}</td></tr>)}</tbody></table></div></div>}
  </>);
}

export function Compare() {
  const [task, setTask] = useState("readmission"); const [metric, setMetric] = useState("f1"); const [d, setD] = useState<any>(null);
  const clf = ["readmission", "discharge"].includes(task); const mets = clf ? ["f1", "recall", "precision", "accuracy", "roc_auc", "pr_auc", "train_time_s", "predict_time_s"] : ["rmse", "mae", "r2", "train_time_s", "predict_time_s"];
  useEffect(() => { if (!mets.includes(metric)) setMetric(mets[0]); }, [task]);
  useEffect(() => { get(`/models/comparison?task=${task}&metric=${mets.includes(metric) ? metric : mets[0]}`).then(setD); }, [task, metric]);
  return (<><div className="glass card" style={{ display: "flex", gap: 10, flexWrap: "wrap" }}><Sel v={task} set={setTask} opts={[["readmission", "Readmission (classification)"], ["discharge", "Discharge (classification)"], ["length_of_stay", "Length of stay (regression)"], ["billing", "Billing (regression)"]]} /><Sel v={metric} set={setMetric} opts={mets.map(m => [m, m.replace(/_/g, " ")])} /></div>
    {d && d.ranking.length === 0 ? <div className="note"><AlertTriangle size={16} />No trained models for this task yet. Train some on the matching page first.</div> : d && <>
      <div className="note" style={{ background: "rgba(31,143,120,.1)", borderColor: "rgba(31,143,120,.3)" }}><CheckCircle2 size={16} style={{ flex: "none" }} />{d.recommendation}</div>
      <div className="glass card"><h3>Ranking by {metric.replace(/_/g, " ")}</h3><ResponsiveContainer width="100%" height={Math.max(260, d.ranking.length * 26)}><BarChart data={d.ranking} layout="vertical" margin={{ left: 90 }}><CartesianGrid stroke="rgba(0,0,0,.05)" horizontal={false} /><XAxis type="number" tick={{ fontSize: 11 }} /><YAxis dataKey="label" type="category" tick={{ fontSize: 11 }} width={140} /><Tooltip {...tip} /><Bar dataKey={metric} radius={[0, 8, 8, 0]}>{d.ranking.map((_: any, i: number) => <Cell key={i} fill={i === 0 ? "#1f8f78" : "#b9b4dc"} />)}</Bar></BarChart></ResponsiveContainer></div>
      <div className="glass card scroll"><table><thead><tr><th>#</th><th>Model</th>{mets.map(m => <th key={m} className="n">{m.replace(/_/g, " ")}</th>)}</tr></thead><tbody>{d.ranking.map((r: any, i: number) => <tr key={r.model} style={i === 0 ? { background: "rgba(31,143,120,.08)" } : {}}><td>{i + 1}</td><td>{r.label}</td>{mets.map(m => <td key={m} className="n">{r[m] ?? "n/a"}</td>)}</tr>)}</tbody></table></div></>}</>);
}

const useTrained = () => { const [t, setT] = useState<string[]>([]); useEffect(() => { get("/models?task=readmission").then(d => setT(d.models.filter((m: any) => m.status === "trained").map((m: any) => m.name))); }, []); return t; };
const NoModels = () => <div className="note"><AlertTriangle size={16} style={{ flex: "none" }} />No trained readmission model yet. Open Classification and train at least one (or Train All) first.</div>;

export function Explain() {
  const t = useTrained(); const [m, setM] = useState(""); const [d, setD] = useState<any>(null); const [sh, setSh] = useState<any>(null); const [err, setErr] = useState(""); const [serr, setSerr] = useState("");
  useEffect(() => { if (t.length && !m) setM(t.includes("random_forest") ? "random_forest" : t[0]); }, [t]);
  useEffect(() => { if (m) { setD(null); setSh(null); setErr(""); setSerr(""); get(`/explain/${m}?task=readmission`).then(setD).catch(e => setErr(String(e))); get(`/explain/${m}/shap?task=readmission`).then(setSh).catch(e => setSerr(String(e))); } }, [m]);
  if (!t.length) return <NoModels />;
  return (<><div className="glass card"><Sel v={m} set={setM} opts={t.map(x => [x, x.replace(/_/g, " ")])} /><p style={{ marginTop: 8 }}>Two global methods are shown. Permutation importance asks how much held-out F1 drops when a feature is shuffled; SHAP attributes each prediction to features and adds direction.</p><Err m={err} /></div>
    {d && <div className="glass card"><h3>Permutation importance</h3><p>{d.method} (scored by {d.scoring})</p><ResponsiveContainer width="100%" height={300}><BarChart data={d.features} layout="vertical" margin={{ left: 40 }}><CartesianGrid stroke="rgba(0,0,0,.05)" horizontal={false} /><XAxis type="number" tick={{ fontSize: 11 }} /><YAxis dataKey="feature" type="category" width={120} tick={{ fontSize: 11 }} /><Tooltip {...tip} /><Bar dataKey="importance" fill="#8b84c4" radius={[0, 8, 8, 0]} /></BarChart></ResponsiveContainer></div>}
    {serr && <div className="note"><AlertTriangle size={16} style={{ flex: "none" }} />SHAP unavailable for this model: {serr}</div>}
    {sh && <div className="glass card"><h3>SHAP global impact</h3><p>Mean |SHAP| over {sh.n_samples} held-out admissions · output units: {sh.units} · baseline {sh.base_value}</p><ResponsiveContainer width="100%" height={300}><BarChart data={sh.features} layout="vertical" margin={{ left: 40 }}><CartesianGrid stroke="rgba(0,0,0,.05)" horizontal={false} /><XAxis type="number" tick={{ fontSize: 11 }} /><YAxis dataKey="feature" type="category" width={120} tick={{ fontSize: 11 }} /><Tooltip {...tip} /><Bar dataKey="mean_abs_shap" fill="#1f8f78" radius={[0, 8, 8, 0]} /></BarChart></ResponsiveContainer>
      <div className="scroll"><table><thead><tr><th>Feature</th><th className="n">Mean |SHAP|</th><th>Direction of effect</th></tr></thead><tbody>{sh.features.map((f: any) => <tr key={f.feature}><td>{f.feature}</td><td className="n">{f.mean_abs_shap}</td><td style={{ fontSize: 12.5 }}>{f.direction ?? f.categories?.map((c: any) => `${c.value} ${c.mean_shap > 0 ? "↑" : "↓"}${Math.abs(c.mean_shap)}`).join(" · ")}</td></tr>)}</tbody></table></div></div>}</>);
}

export function Simulator() {
  const t = useTrained(); const [o, setO] = useState<any>(null); const [m, setM] = useState(""); const [x, setX] = useState<any>({ age: 60 }); const [lo, setLo] = useState(.3); const [hi, setHi] = useState(.6); const [r, setR] = useState<any>(null); const [s, setS] = useState<any>(null); const [err, setErr] = useState(""); const [ex, setEx] = useState<any>(null); const [exErr, setExErr] = useState("");
  useEffect(() => { get("/dataset/options").then(d => { setO(d); setX({ age: 60, gender: d.gender[0], department: d.department[0], diagnosis: d.diagnosis[0], insurance_type: d.insurance_type[0], admission_type: d.admission_type[0] }); }); }, []);
  useEffect(() => { if (t.length && !m) setM(t.includes("logistic_regression") ? "logistic_regression" : t[0]); }, [t]);
  useEffect(() => { if (!m || !o) return; const id = setTimeout(() => { setErr(""); post("/simulator/what-if", { model: m, inputs: x, low: lo, high: hi }).then(setR).catch(e => setErr(String(e))); get(`/risk/stratification?model=${m}&low=${lo}&high=${hi}`).then(setS).catch(() => setS(null)); post("/explain/individual", { task: "readmission", model: m, inputs: x }).then(e => { setEx(e); setExErr(""); }).catch(e => { setEx(null); setExErr(String(e)); }); }, 250); return () => clearTimeout(id); }, [m, x, lo, hi, o]);
  if (!t.length) return <NoModels />; if (!o) return null;
  const F = (k: string, label: string) => <label className="fld">{label}<Sel v={x[k]} set={v => setX({ ...x, [k]: v })} opts={o[k].map((v: string) => [v, v])} /></label>;
  const p = r?.probability; const col = r?.risk === "High Risk" ? "#d97b66" : r?.risk === "Medium Risk" ? "#c7a86a" : "#1f8f78";
  return (<div className="grid2" style={{ gridTemplateColumns: "1.1fr 1fr" }}>
    <div className="glass card"><h3>What-if patient simulator</h3><p>Change inputs; the selected trained model re-scores instantly. Experimental estimate, not a diagnosis.</p>
      <label className="fld">Model<Sel v={m} set={setM} opts={t.map(a => [a, a.replace(/_/g, " ")])} /></label><label className="fld">Age: <b>{x.age}</b><input type="range" min={o.age[0]} max={o.age[1]} value={x.age} onChange={e => setX({ ...x, age: +e.target.value })} /></label>
      {F("gender", "Gender")}{F("department", "Department")}{F("diagnosis", "Diagnosis")}{F("insurance_type", "Insurance")}{F("admission_type", "Admission type")}</div>
    <div className="glass card" style={{ textAlign: "center" }}><h3>Model estimate</h3><Err m={err} />
      {r && p != null ? <><div className="ring" style={{ background: `conic-gradient(${col} ${p * 360}deg, rgba(0,0,0,.07) 0)` }}><div>{(p * 100).toFixed(0)}%</div></div><span className="chip" style={{ borderColor: col }}><span className="dot" style={{ background: col }} />{r.risk}</span><p style={{ marginTop: 10 }}>{r.disclaimer}</p></> : r && <p>{r.note}</p>}
      <div style={{ textAlign: "left", marginTop: 10 }}><label className="fld">Medium-risk threshold: <b>{lo.toFixed(2)}</b><input type="range" min={0.05} max={0.9} step={0.05} value={lo} onChange={e => setLo(Math.min(+e.target.value, hi - .05))} /></label><label className="fld">High-risk threshold: <b>{hi.toFixed(2)}</b><input type="range" min={0.1} max={0.95} step={0.05} value={hi} onChange={e => setHi(Math.max(+e.target.value, lo + .05))} /></label></div>
      <div style={{ textAlign: "left", marginTop: 12 }}><h3 style={{ fontSize: 13 }}>Why this estimate? (SHAP)</h3>{ex ? <><ResponsiveContainer width="100%" height={190}><BarChart data={ex.contributions} layout="vertical" margin={{ left: 30 }}><XAxis type="number" tick={{ fontSize: 10 }} /><YAxis dataKey="feature" type="category" width={105} tick={{ fontSize: 10.5 }} /><Tooltip {...tip} /><Bar dataKey="contribution" radius={[0, 6, 6, 0]}>{ex.contributions.map((c: any, i: number) => <Cell key={i} fill={c.contribution >= 0 ? "#d97b66" : "#1f8f78"} />)}</Bar></BarChart></ResponsiveContainer><small>Orange pushes the model output up, green pushes it down; units: {ex.units}. {ex.note}</small></> : <small>{exErr || "Computing…"}</small>}</div>
      {s && <table style={{ marginTop: 8 }}><thead><tr><th>Band (held-out test)</th><th className="n">Admissions</th><th className="n">Actual readmit %</th></tr></thead><tbody>{s.bands.map((b: any) => <tr key={b.band}><td>{b.band}</td><td className="n">{b.patients}</td><td className="n">{b.actual_readmission_rate ?? "n/a"}</td></tr>)}</tbody></table>}</div></div>);
}

export function Fairness() {
  const t = useTrained(); const [m, setM] = useState(""); const [d, setD] = useState<any>(null);
  useEffect(() => { if (t.length && !m) setM(t[0]); }, [t]); useEffect(() => { if (m) get(`/fairness/${m}`).then(setD).catch(() => setD(null)); }, [m]);
  if (!t.length) return <NoModels />;
  return (<><div className="glass card"><Sel v={m} set={setM} opts={t.map(a => [a, a.replace(/_/g, " ")])} /><p style={{ marginTop: 8 }}>{d?.note}</p></div>
    {d && <div className="glass card scroll"><table><thead><tr><th>Attribute</th><th>Group</th><th className="n">n</th><th className="n">Positives</th><th className="n">Recall</th><th className="n">Precision</th><th className="n">F1</th><th className="n">Flagged</th><th></th></tr></thead>
      <tbody>{d.groups.map((g: any) => <tr key={g.attribute + g.group}><td>{g.attribute}</td><td>{g.group}</td><td className="n">{g.n}</td><td className="n">{g.positives}</td><td className="n">{g.recall}</td><td className="n">{g.precision}</td><td className="n">{g.f1}</td><td className="n">{g.flagged_rate}</td><td>{g.warning && <span className="tag" style={{ background: "rgba(217,123,102,.18)", color: "#a2493c" }}>{g.warning}</span>}</td></tr>)}</tbody></table></div>}</>);
}

export function HistoryPg() {
  const [h, setH] = useState<any[] | null>(null); useEffect(() => { get("/training-history").then(setH); }, []);
  if (!h) return null; if (!h.length) return <div className="note"><AlertTriangle size={16} />No training runs yet this session.</div>;
  return (<div className="glass card scroll"><table><thead><tr><th>Time</th><th>Task</th><th>Model</th><th>Split</th><th>Status</th><th className="n">Seconds</th><th>Metrics</th><th>Parameters</th></tr></thead>
    <tbody>{h.map((r, i) => <tr key={i}><td>{r.trained_at.replace("T", " ")}</td><td>{r.task}</td><td>{r.label}</td><td>{r.split}</td><td><Status s={r.status} /></td><td className="n">{r.train_time_s ?? "—"}</td><td style={{ fontSize: 12 }}>{Object.entries(r.metrics || {}).filter(([k]) => ["f1", "recall", "roc_auc", "rmse", "r2", "silhouette"].includes(k)).map(([k, v]) => `${k} ${v}`).join(" · ")}</td><td style={{ fontSize: 11, maxWidth: 260, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={r.params}>{r.params}</td></tr>)}</tbody></table></div>);
}

export function Reports() {
  const { qs } = useContext(FilterCtx); const t = useTrained(); const [m, setM] = useState(""); useEffect(() => { if (t.length && !m) setM(t.includes("xgboost") ? "xgboost" : t[0]); }, [t]);
  const L = [["Cleaned dataset (CSV, patient IDs removed)", "/api/reports/export?kind=clean"], ["Dataset summary statistics (CSV)", "/api/reports/export?kind=summary"], ["Readmission model comparison (CSV)", "/api/reports/export?kind=comparison&task=readmission"], ["Discharge model comparison (CSV)", "/api/reports/export?kind=comparison&task=discharge"], ["Length-of-stay comparison (CSV)", "/api/reports/export?kind=comparison&task=length_of_stay"], ["Billing comparison (CSV)", "/api/reports/export?kind=comparison&task=billing"]];
  const P = [["Readmission evaluation report (PDF)", "/api/reports/pdf?kind=evaluation&task=readmission"], ["Discharge evaluation report (PDF)", "/api/reports/pdf?kind=evaluation&task=discharge"], ["Length-of-stay evaluation report (PDF)", "/api/reports/pdf?kind=evaluation&task=length_of_stay"], ["Billing evaluation report (PDF)", "/api/reports/pdf?kind=evaluation&task=billing"], ["Analytics report with current filters (PDF)", "/api/reports/pdf?kind=analytics" + (qs ? "&" + qs : "")]];
  const A = ({ l, u }: any) => <a className="btn" style={{ display: "flex", margin: "8px 0", textDecoration: "none", width: "fit-content" }} href={u} download><Download size={14} />{l}</a>;
  return (<div className="chart2"><div className="glass card"><h3>CSV exports</h3><p>Empty comparisons return a clear error until models are trained.</p>{L.map(([l, u]) => <A key={u} l={l} u={u} />)}</div>
    <div className="glass card"><h3>PDF reports</h3><p>Generated on demand from live results. No patient identifiers included.</p>{P.map(([l, u]) => <A key={u} l={l} u={u} />)}</div>
    <div className="glass card"><h3>Confusion matrix image</h3><p>Trained readmission models</p>{t.length ? <><Sel v={m} set={setM} opts={t.map(a => [a, a.replace(/_/g, " ")])} />{m && <><img alt="confusion matrix" src={`/api/reports/confusion-matrix?model=${m}&task=readmission`} style={{ width: 260, display: "block", margin: "10px 0", borderRadius: 12 }} /><A l="Download PNG" u={`/api/reports/confusion-matrix?model=${m}&task=readmission`} /></>}</> : <NoModels />}</div></div>);
}
