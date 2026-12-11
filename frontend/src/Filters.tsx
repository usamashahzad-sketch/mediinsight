import { useEffect } from "react";
import { RotateCcw, Filter } from "lucide-react";
import { useApi } from "./lib";
export const EMPTY: any = { start: "", end: "", age_min: "", age_max: "", department: [], diagnosis: [], gender: [], insurance_type: [], admission_type: [], discharge_status: [] };
export const toQs = (f: any) => { const p = new URLSearchParams(); for (const [k, v] of Object.entries(f)) { if (Array.isArray(v)) { if (v.length) p.set(k, v.join("|")); } else if (v !== "") p.set(k, String(v)); } return p.toString(); };
const LAB: any = { department: "Department", diagnosis: "Diagnosis", gender: "Gender", insurance_type: "Insurance", admission_type: "Admission type", discharge_status: "Discharge" };
export function FilterBar({ f, setF }: { f: any; setF: (x: any) => void }) {
  const o = useApi<any>("/filters/options", false).d;
  useEffect(() => { const h = (e: MouseEvent) => document.querySelectorAll("details.dd[open]").forEach(d => { if (!d.contains(e.target as Node)) d.removeAttribute("open"); }); document.addEventListener("mousedown", h); return () => document.removeEventListener("mousedown", h); }, []);
  if (!o) return null;
  const active = Object.values(f).filter(v => Array.isArray(v) ? v.length : v !== "").length;
  return (<div className="glass fbar"><span className="chip"><Filter size={13} />Filters{active ? ` · ${active} active` : ""}</span>
    <input type="date" min={o.date[0]} max={o.date[1]} value={f.start} onChange={e => setF({ ...f, start: e.target.value })} title="From" /><input type="date" min={o.date[0]} max={o.date[1]} value={f.end} onChange={e => setF({ ...f, end: e.target.value })} title="To" />
    <input type="number" placeholder="Age ≥" min={o.age[0]} max={o.age[1]} value={f.age_min} onChange={e => setF({ ...f, age_min: e.target.value })} /><input type="number" placeholder="Age ≤" min={o.age[0]} max={o.age[1]} value={f.age_max} onChange={e => setF({ ...f, age_max: e.target.value })} />
    {Object.keys(LAB).map(k => <details className="dd" key={k}><summary>{LAB[k]}{f[k].length ? ` (${f[k].length})` : ""}</summary><div className="pop">{o[k].map((v: string) => <label key={v}><input type="checkbox" checked={f[k].includes(v)} onChange={e => setF({ ...f, [k]: e.target.checked ? [...f[k], v] : f[k].filter((x: string) => x !== v) })} />{v}</label>)}</div></details>)}
    {active > 0 && <button className="btn" onClick={() => setF(EMPTY)}><RotateCcw size={13} />Reset</button>}</div>);
}
