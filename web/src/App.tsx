import { Suspense, lazy, useEffect, useRef, useState } from "react";
import Home from "./pages/Home";
import { Loading } from "./ui";
const pages = {
  "": { t: "Home", C: Home },
  explore: { t: "Explore the Sun", C: lazy(() => import("./pages/Explore")) },
  predict: { t: "Try the AI", C: lazy(() => import("./pages/Predict")) },
  how: { t: "How it works", C: lazy(() => import("./pages/How")) },
  results: { t: "Results", C: lazy(() => import("./pages/Results")) },
  impact: { t: "Why it matters", C: lazy(() => import("./pages/Impact")) },
  about: { t: "About", C: lazy(() => import("./pages/About")) },
} as const;
type Key = keyof typeof pages;
const read = (): Key => { const k = location.hash.replace(/^#\/?/, "").split("/")[0]; return k in pages ? (k as Key) : ""; };

export default function App() {
  const [key, set] = useState<Key>(read); const [menu, setMenu] = useState(false); const main = useRef<HTMLElement>(null); const first = useRef(true);
  useEffect(() => { const f = () => { set(read()); setMenu(false); }; addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  useEffect(() => {
    document.title = key ? `${pages[key].t} | SolarSight AI` : "SolarSight AI: can AI see a solar flare coming?";
    if (first.current) { first.current = false; return; }
    window.scrollTo({ top: 0, behavior: "instant" }); main.current?.focus({ preventScroll: true });
  }, [key]);
  const C = pages[key].C;
  const links = (Object.keys(pages) as Key[]).map((k) => <a key={k} href={`#/${k}`} aria-current={k === key ? "page" : undefined} className={`block rounded-full px-3.5 py-2.5 text-[.975rem] font-medium transition-colors xl:py-1.5 ${k === key ? "bg-[#22356a] text-white" : "text-soft hover:text-white"}`}>{pages[k].t}</a>);
  return (
    <>
      <a href="#main" onClick={(e) => { e.preventDefault(); main.current?.focus(); }} className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded focus:bg-amber focus:px-4 focus:py-2 focus:text-black">Skip to content</a>
      <header className="sticky top-0 z-40 border-b border-line/70 bg-deep/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-5 py-3 sm:px-8">
          <a href="#/" className="flex items-center gap-2.5 text-lg font-bold" style={{ fontStretch: "118%" }}><img src="/icon.svg" alt="" width="30" height="30" />SolarSight AI</a>
          <nav aria-label="Main" className="hidden gap-0.5 xl:flex">{links}</nav>
          <button type="button" aria-expanded={menu} aria-controls="menu" onClick={() => setMenu(!menu)} className="min-h-11 rounded-full border border-[#4a5f95] px-4 font-medium xl:hidden">{menu ? "Close" : "Menu"}</button>
        </div>
        {menu && <nav id="menu" aria-label="Main" className="border-t border-line px-3 py-3 xl:hidden">{links}</nav>}
      </header>
      <main id="main" ref={main} tabIndex={-1} className="outline-none"><Suspense fallback={<div className="mx-auto max-w-6xl px-8"><Loading /></div>}><C /></Suspense></main>
      <footer className="border-t border-line bg-deep"><div className="mx-auto max-w-6xl px-5 py-10 text-[.95rem] text-soft sm:px-8">
        <p className="max-w-[75ch]"><b className="text-ink">This is a student research prototype, not a space-weather forecast.</b> Every result uses past observations from 2012 to 2017. For official forecasts, visit <a className="link" href="https://www.swpc.noaa.gov/">NOAA's Space Weather Prediction Center</a>.</p>
        <p className="mt-3 max-w-[75ch]">Solar images courtesy of NASA/SDO and the AIA, EVE and HMI science teams. Dataset: SDOBenchmark, FHNW. <a className="link" href="https://github.com/samarth426/solarsight-ai">Code on GitHub</a></p></div></footer>
    </>
  );
}
