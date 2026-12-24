import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { GLOSSARY, type TermKey } from "./glossary";
import { goes } from "./data";

/** A word with a plain-English definition on hover, focus or tap. */
export function Term({ k, children }: { k: TermKey; children: ReactNode }) {
  const id = useId(); const [open, set] = useState(false); const tip = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => { // keep the box on screen when the word sits near an edge
    const el = tip.current; if (!el) return;
    const b = el.getBoundingClientRect(), right = document.documentElement.clientWidth - 12;
    el.style.marginLeft = `${b.left < 12 ? 12 - b.left : b.right > right ? right - b.right : 0}px`;
  }, [open]);
  return (
    <span className="relative inline-block" onMouseEnter={() => set(true)} onMouseLeave={() => set(false)}>
      <button type="button" aria-describedby={open ? id : undefined} onFocus={() => set(true)} onBlur={() => set(false)} onClick={() => set(true)} onKeyDown={(e) => e.key === "Escape" && set(false)}
        className="cursor-help text-ink underline decoration-amber decoration-dotted decoration-2 underline-offset-4">{children}</button>
      {open && <span ref={tip} id={id} role="tooltip" className="absolute left-1/2 top-full z-30 block w-64 max-w-[78vw] -translate-x-1/2 pt-2 text-left">
        <span className="block rounded-lg border border-[#4a5f95] bg-[#1a2b57] p-3 text-[.9375rem] font-normal leading-snug text-ink shadow-xl"><b className="mb-1 block text-amber">{GLOSSARY[k][0]}</b>{GLOSSARY[k][1]}</span></span>}
    </span>
  );
}

export function Page({ title, lead, children }: { title: string; lead: ReactNode; children: ReactNode }) {
  return <div className="mx-auto max-w-6xl px-5 pb-24 pt-12 sm:px-8 sm:pt-16"><h1 tabIndex={-1} className="max-w-[20ch] text-4xl outline-none sm:text-5xl">{title}</h1><p className="lead mt-5">{lead}</p>{children}</div>;
}
export function Block({ title, intro, children, id }: { title: string; intro?: ReactNode; children: ReactNode; id?: string }) {
  return <section id={id} className="mt-20 scroll-mt-24"><h2 className="max-w-[28ch] text-2xl sm:text-3xl">{title}</h2>{intro && <p className="copy mt-3">{intro}</p>}<div className="mt-7">{children}</div></section>;
}
/** Progressive disclosure: advanced detail stays one click away. */
export function More({ label, children }: { label: string; children: ReactNode }) {
  return <details className="group mt-5 border-t border-line pt-3"><summary className="flex min-h-11 cursor-pointer list-none items-center gap-3 font-semibold text-ion [&::-webkit-details-marker]:hidden"><span aria-hidden className="grid h-6 w-6 place-items-center rounded-full border border-current text-base leading-none group-open:hidden">+</span><span aria-hidden className="hidden h-6 w-6 place-items-center rounded-full border border-current text-base leading-none group-open:grid">−</span>{label}</summary><div className="copy space-y-3 pb-2 pt-2 text-base">{children}</div></details>;
}
export function Choice<T extends string>({ label, options, value, onChange }: { label: string; options: { v: T; t: string }[]; value: T; onChange: (v: T) => void }) {
  return <div role="group" aria-label={label} className="flex flex-wrap gap-2">{options.map((o) => <button key={o.v} type="button" aria-pressed={o.v === value} onClick={() => onChange(o.v)}
    className={`min-h-11 rounded-full border px-4 text-[.975rem] font-medium transition-colors ${o.v === value ? "border-ion bg-ion text-[#04182b]" : "border-[#4a5f95] text-ink hover:bg-[#1a2b57]"}`}>{o.t}</button>)}</div>;
}
export function Loading({ error }: { error?: boolean }) {
  return <p role="status" className="copy py-16">{error ? "The results file didn't load. Check your connection and reload the page." : "Loading the results…"}</p>;
}

const LO = -9, HI = -2.6, at = (f: number) => `${Math.min(100, Math.max(0, ((Math.log10(Math.max(f, 1e-9)) - LO) / (HI - LO)) * 100))}%`;
const ZONES = [["Quiet", -9, -7, "#33466f"], ["B", -7, -6, "#2f6f9c"], ["C", -6, -5, "#b8893a"], ["M", -5, -4, "#d9722a"], ["X", -4, -2.6, "#cf3f3a"]] as const;
/** The one ruler used everywhere: flare strength from quiet to X. */
export function FluxScale({ pred, low, high, actual }: { pred?: number; low?: number; high?: number; actual?: number }) {
  const mark = (f: number, t: string, c: string, top: boolean) => { const p = parseFloat(at(f)), side = p > 78 ? "end" : p < 14 ? "start" : "center"; return <div className={`absolute z-10 flex w-max ${top ? "flex-col" : "flex-col-reverse"}`} style={{ left: at(f), [top ? "bottom" : "top"]: "100%", alignItems: side === "center" ? "center" : `flex-${side}`, transform: `translateX(${side === "end" ? "-100%" : side === "start" ? "0" : "-50%"})` }}><span className="whitespace-nowrap text-sm font-semibold" style={{ color: c }}>{t}</span><span className="block h-3 w-[3px]" style={{ background: c }} /></div>; };
  return (
    <div className="py-9" role="img" aria-label={[pred && `AI forecast ${goes(pred)}`, low && high && `likely range ${goes(low)} to ${goes(high)}`, actual && `actual ${goes(actual)}`].filter(Boolean).join(", ")}>
      <div className="relative">
        {pred !== undefined && mark(pred, `AI: ${goes(pred)}`, "#56c4ff", true)}
        {actual !== undefined && mark(actual, `Happened: ${goes(actual)}`, "#ffffff", false)}
        <div className="flex h-9 overflow-hidden rounded-md">{ZONES.map(([n, a, b, c]) => <div key={n} className="grid place-items-center text-sm font-bold" style={{ width: `${((b - a) / (HI - LO)) * 100}%`, background: c, color: n === "C" || n === "M" ? "#1c1100" : "#fff" }}>{n}</div>)}</div>
        {low !== undefined && high !== undefined && <div className="absolute inset-y-0 rounded border-2 border-ion bg-ion/10" style={{ left: at(low), right: `calc(100% - ${at(high)})` }} />}
      </div>
    </div>
  );
}
