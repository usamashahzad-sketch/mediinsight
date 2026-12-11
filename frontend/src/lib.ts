import { createContext, useContext, useEffect, useState } from "react";
export const FilterCtx = createContext<{ qs: string }>({ qs: "" });
export function useApi<T = any>(path: string, filtered = true) {
  const { qs } = useContext(FilterCtx);
  const full = "/api" + path + (filtered && qs ? (path.includes("?") ? "&" : "?") + qs : "");
  const [d, setD] = useState<T | null>(null); const [e, setE] = useState("");
  useEffect(() => { let on = true; setE(""); fetch(full).then(async r => { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); }).then(x => on && setD(x)).catch(x => on && setE(String(x))); return () => { on = false; }; }, [full]);
  return { d, e };
}
export const money = (n: number) => n >= 1e9 ? `${(n / 1e9).toFixed(2)}B` : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n);
