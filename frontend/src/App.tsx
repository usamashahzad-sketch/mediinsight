import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { LayoutDashboard, Building2, Table2, ShieldCheck, Brain, FlaskConical, Layers, GitCompare, Eye, SlidersHorizontal, History, FileText, Info, Search, Bell, Scale, TrendingUp, Wallet, Repeat, Users, Stethoscope } from "lucide-react";
import Logo from "./Logo";
import { FilterCtx, useApi } from "./lib";
import { FilterBar, EMPTY, toQs } from "./Filters";
import { Overview, Hospital, Trends, Financial, Readmissions, Explorer, Quality, Segmentation, About } from "./Pages";
import { TrainPage, Unsup, Compare, Explain, Simulator, Fairness, HistoryPg, Reports } from "./Ml";

const CLF = () => <TrainPage kind="clf" key="c" />, REG = () => <TrainPage kind="reg" key="r" />;
type Row = [string, string, any, any, string, string, boolean?];
const PAGES: Row[] = [ // id, nav label, icon, component, title, subtitle, filters?
  ["overview", "Overview", LayoutDashboard, Overview, "Executive Overview", "Live figures from the hospital admissions dataset", true],
  ["hospital", "Hospital Analytics", Building2, Hospital, "Hospital Analytics", "Departments, discharge outcomes and patient satisfaction", true],
  ["trends", "Admission Trends", TrendingUp, Trends, "Admission Trend Analysis", "Daily, weekly and monthly patterns with department trends", true],
  ["financial", "Financial", Wallet, Financial, "Financial Analytics", "Billing by department, diagnosis, insurance and admission type", true],
  ["readmit", "Readmission", Repeat, Readmissions, "Readmission Analytics", "Observed 30-day readmission statistics", true],
  ["explorer", "Dataset Explorer", Table2, Explorer, "Dataset Explorer", "Source, schema and searchable records", true],
  ["quality", "Data Quality", ShieldCheck, Quality, "Data Cleaning & Quality", "Transparent quality score, preprocessing and leakage controls"],
  ["clf", "Classification", Brain, CLF, "Classification Models", "20 supervised models, real backend training"],
  ["reg", "Regression Lab", FlaskConical, REG, "Regression Laboratory", "10 regressors for stay length and billing"],
  ["unsup", "Unsupervised", Layers, Unsup, "Unsupervised Learning", "K-Means, Agglomerative, DBSCAN"],
  ["segment", "Patient Segments", Users, Segmentation, "Patient Segmentation", "Data-driven admission segments"],
  ["compare", "Model Comparison", GitCompare, Compare, "Model Comparison Laboratory", "Rank trained models by any metric"],
  ["explain", "Explainable AI", Eye, Explain, "Explainable AI Center", "Permutation importance and SHAP"],
  ["sim", "Patient Simulator", SlidersHorizontal, Simulator, "Patient Risk Simulator", "What-if scoring, risk bands and per-prediction explanation"],
  ["fair", "Fairness", Scale, Fairness, "Fairness & Subgroup Analysis", "Per-group performance with sample-size warnings"],
  ["history", "Training History", History, HistoryPg, "Model Training History", "Every training run, saved across restarts"],
  ["reports", "Reports", FileText, Reports, "Reports & Exports", "CSV, PDF and image exports from real results", true],
  ["about", "About Project", Info, About, "About Project", "Credits and disclaimer"]];

function Shell({ pg, setPg, f, setF }: any) {
  const h = useApi<any>("/health", false); const [sq, setSq] = useState(""); const row = PAGES.find(p => p[0] === pg)!; const Page = row[3];
  return (<div className="app"><aside className="glass side"><div className="brand"><Logo /><div><b>MediInsight</b><small>Hospital Intelligence</small></div></div>
    {PAGES.map(([id, label, I], i) => <div key={id}>{(i === 0 || i === 7) && <div className="sec">{i === 0 ? "Analytics" : "Machine learning"}</div>}{i === 12 && <div className="sec">Insight & delivery</div>}
      <button className={`nav ${id === pg ? "on" : ""}`} onClick={() => setPg(id)}>{id === pg && <motion.span layoutId="pill" className="pill" />}<I size={17} /><span>{label}</span></button></div>)}</aside>
    <div className="main"><header className="glass top"><div className="search"><Search size={16} /><input placeholder="Search pages…" value={sq} onChange={e => setSq(e.target.value)} onKeyDown={e => { if (e.key === "Enter") { const m = PAGES.find(p => (p[1] + p[4]).toLowerCase().includes(sq.toLowerCase())); if (m) { setPg(m[0]); setSq(""); } } }} /></div>
      <span className="chip"><Brain size={14} />Task: 30-day readmission</span><span className="chip"><span className={`dot ${h.e ? "bad" : ""}`} />{h.e ? "Backend offline" : h.d ? `${h.d.rows.toLocaleString()} rows loaded` : "Connecting…"}</span><Bell size={18} color="#7a7f87" /><div className="avatar">MI</div></header>
      <div><h1>{row[4]}</h1><div className="sub">{row[5]}</div></div>{row[6] && <FilterBar f={f} setF={setF} />}
      <AnimatePresence mode="wait"><motion.div key={pg} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: .2 }} className="flex flex-col gap-3.5"><Page /></motion.div></AnimatePresence>
      <div className="note"><Stethoscope size={16} style={{ flex: "none" }} />This platform is designed for educational and analytical purposes only. Predictions are experimental model estimates and must not be used as medical diagnoses, treatment recommendations, or replacements for qualified healthcare professionals.</div>
      <footer className="foot">Presented by <button onClick={() => setPg("about")}>Husna Tariq</button></footer></div></div>);
}
export default function App() {
  const [pg, setPg] = useState("overview"); const [f, setF] = useState<any>(EMPTY);
  return <FilterCtx.Provider value={{ qs: toQs(f) }}><div className="bg" /><Shell pg={pg} setPg={setPg} f={f} setF={setF} /></FilterCtx.Provider>;
}
