import { useEffect, useState } from "react";

export type Case = { id: string; region: number; start: string; cls: Cls; actual: number; pred: number; low: number; high: number; score: number; flag: 0 | 1 | 2; inputs: number };
export type Cls = "Quiet" | "B" | "C" | "M" | "X";
export type Forecast = { flux: number; low: number; high: number; tree_flux: number; cnn_flux: number; p_mclass: number; alert: 0 | 1 | 2; inputs_present: number; percentiles: Record<string, number | null>; warning: string | null };
export type Example = { id: string; note: string; region: number; start: string; actual: number; forecast: Forecast; occlusion: number[][] };
export type Score = { mae: number; mae_ci: number[]; log_mae: number; log_mae_ci: number[]; within_10x: number; rank_corr: number };
export type Alert = { tss: number; tss_ci: number[]; recall: number; precision: number; hits: number; misses: number; false_alarms: number; correct_quiet: number };
export type Site = {
  final: string; baseline: string; n_train: number; n_test: number; test: Record<string, Score>;
  mae_vs_baseline: { diff: number; ci: number[] }; log_mae_vs_baseline: { diff: number; ci: number[]; better_share: number };
  share_of_baseline_mae_from_top_3pct: number; flaring_only: { n: number; rank_corr: number; log_mae: number; constant_mean_log_mae: number };
  by_year: Record<string, { n: number; rank_corr: number }>; rank_corr_of_date_alone: number;
  m_class: { auc: number; average_precision: number; base_rate: number; watch: Alert; warning: Alert };
  pr_curve: [number, number][]; reliability: { n: number; predicted: number; observed: number }[];
  interval: { target: number; test_coverage: number; coverage_when_M_or_X: number; median_width_decades: number };
  by_class: Record<Cls, { n: number; log_mae: number; bias: number; baseline_log_mae: number }>;
  by_completeness: Record<string, { n: number; log_mae: number; baseline_log_mae: number }>;
  importance: Record<string, number>; v1: { mae: number; log_mae: number; hits: number; false_alarms: number; coverage: number };
  audit: Record<string, any>; experiments: Record<string, Record<string, any>>;
};

const store = new Map<string, Promise<unknown>>();
export function useData<T>(name: "site" | "cases" | "examples"): { data?: T; error?: boolean } {
  const [state, set] = useState<{ data?: T; error?: boolean }>({});
  useEffect(() => {
    let on = true;
    if (!store.has(name)) store.set(name, fetch(`/data/${name}.json`).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); }));
    store.get(name)!.then((data) => on && set({ data: data as T })).catch(() => { store.delete(name); on && set({ error: true }); });
    return () => { on = false; };
  }, [name]);
  return state;
}

/** GOES class label, same rule as solarsight/metrics.py */
export function goes(flux: number): string {
  if (flux < 1e-8) return "Quiet";
  const [l, b] = ([["X", 1e-4], ["M", 1e-5], ["C", 1e-6], ["B", 1e-7], ["A", 1e-8]] as [string, number][]).find(([, v]) => flux >= v)!;
  return `${l}${(flux / b).toFixed(1)}`;
}
export const letter = (flux: number) => { const g = goes(flux); return g === "Quiet" ? "Quiet" : g[0]; };
export const when = (iso: string) => new Date(iso.length < 20 ? iso.replace("Z", ":00Z") : iso).toLocaleString("en-GB", { day: "numeric", month: "long", year: "numeric", hour: "2-digit", minute: "2-digit", timeZone: "UTC" }) + " UTC";
export const pct = (v: number) => `${Math.round(v * 100)}%`;
/** "8 times" from a log error in powers of ten */
export const times = (decades: number) => { const v = 10 ** Math.abs(decades); return v >= 9.5 ? String(Math.round(v)) : v.toFixed(1).replace(/\.0$/, ""); };
export const FLAGS = ["Low", "Elevated", "High"] as const;
export const COLOR: Record<string, string> = { Quiet: "#7f93c4", A: "#7f93c4", B: "#56c4ff", C: "#ffd98a", M: "#ff9a3d", X: "#ff5a4d" };

// Live model. The site works without it, using saved results from the same model.
export const API = (import.meta.env.VITE_API_URL as string | undefined) ?? "https://solarsight-api.onrender.com";
export async function api<T>(path: string, init?: RequestInit, timeoutMs = 100_000): Promise<T> {
  const stop = AbortSignal.timeout(timeoutMs);
  const r = await fetch(API + path, { ...init, signal: stop });
  if (!r.ok) { const d = await r.json().catch(() => null); throw new Error(typeof d?.detail === "string" ? d.detail : `The model server answered with error ${r.status}.`); }
  return r.json();
}
