import { useState } from "react";
import { COLOR, goes } from "../data";
import { GLOSSARY } from "../glossary";
import { Block, Choice, Page, Term } from "../ui";

const STAGES = [
  { t: "Calm loops", d: "Hot gas rises and falls inside the Sun and drags magnetic field lines with it. Some push through the surface and form arches." },
  { t: "Twist", d: "The surface keeps moving. The roots of the arches shift and spin, so the loops twist and store energy like a wound rubber band." },
  { t: "Snap", d: "Opposite field lines are squeezed together until they break and rejoin in a simpler shape. Scientists call this magnetic reconnection." },
  { t: "Flash", d: "The stored energy escapes in minutes. Gas heats to millions of degrees and shines in X-rays. That's the flare." },
];
function Loops({ k }: { k: number }) {
  const tw = [0, 26, 34, 6][k];
  return <svg viewBox="0 0 400 250" className="w-full" role="img" aria-label={`Diagram: ${STAGES[k].t}`}>
    <defs><radialGradient id="g"><stop offset="0" stopColor="#fff" /><stop offset=".35" stopColor="#ffd27a" /><stop offset="1" stopColor="#ff7a30" stopOpacity="0" /></radialGradient></defs>
    {k >= 2 && <circle cx="200" cy={k === 2 ? 96 : 110} r={k === 2 ? 22 : 105} fill="url(#g)" opacity={k === 2 ? 0.95 : 0.85} />}
    {[0, 1, 2, 3].map((n) => { const w = 60 + n * 26, h = 50 + n * 38, y = 205; const top = y - h * (k === 3 ? 0.72 : 1);
      return <path key={n} d={`M${200 - w} ${y} C${200 - w + tw} ${top + 30}, ${200 - w * 0.4 + tw * (n % 2 ? 1.6 : -1.6)} ${top}, 200 ${top + (k === 2 ? 14 : 0)} S${200 + w - tw} ${top + 30}, ${200 + w} ${y}`} fill="none" stroke={n % 2 ? "#ffb347" : "#ffd98a"} strokeWidth="3.5" strokeLinecap="round" />; })}
    <path d="M0 205 Q200 180 400 205 V250 H0Z" fill="#ff7a30" /><path d="M0 205 Q200 180 400 205" stroke="#ffd98a" strokeWidth="3" fill="none" />
    <text x="92" y="236" fill="#1c1100" fontSize="17" fontWeight="700" textAnchor="middle">N</text><text x="308" y="236" fill="#1c1100" fontSize="17" fontWeight="700" textAnchor="middle">S</text>
  </svg>;
}

// NOAA radio blackout scale: https://www.swpc.noaa.gov/noaa-scales-explanation
const RADIO: [number, string, string][] = [[2e-3, "Extreme", "Shortwave radio can fail across the whole sunlit side of Earth for hours."], [1e-3, "Severe", "Shortwave radio can fail across most of the sunlit side for one to two hours."], [1e-4, "Strong", "Wide shortwave radio blackouts, with contact lost for about an hour on the sunlit side."], [5e-5, "Moderate", "Limited shortwave blackouts, with contact lost for tens of minutes."], [1e-5, "Minor", "Weak shortwave fading, with occasional loss of contact."], [0, "None expected", "Too weak for NOAA's radio blackout scale. Most people never notice."]];
function Simulator() {
  const [v, set] = useState(-5.5); const f = 10 ** v, g = goes(f), c = COLOR[g[0]] ?? "#7f93c4", r = RADIO.find(([m]) => f >= m * 0.999)!, x = f / 1e-6;
  return <div className="grid items-center gap-8 rounded-2xl bg-deep p-6 sm:p-8 md:grid-cols-2">
    <div className="relative mx-auto aspect-square w-full max-w-[340px] overflow-hidden" style={{ maskImage: "radial-gradient(closest-side, #000 84%, transparent)" }}><img src="/sun/sun-304-640.webp" width="640" height="640" loading="lazy" className="sun h-full w-full" alt="The Sun in ultraviolet light" />
      <span aria-hidden className="absolute rounded-full" style={{ left: "66%", top: "61%", width: `${8 + (v + 7) * 24}%`, aspectRatio: "1", transform: "translate(-50%,-50%)", background: `radial-gradient(circle, #fff 0 12%, ${c} 30%, transparent 70%)`, transition: "width .2s" }} /></div>
    <div><p className="text-6xl font-bold" style={{ color: c, fontStretch: "118%" }} aria-hidden>{g}</p>
      <label htmlFor="sim" className="mt-5 block font-semibold">Drag to change the flare's strength</label>
      <input id="sim" type="range" min={-7} max={-2.65} step={0.05} value={v} onChange={(e) => set(+e.target.value)} aria-valuetext={`${g}, radio impact ${r[1]}`} className="mt-3 h-11 w-full accent-[#ffb347]" />
      <div className="flex justify-between text-sm text-soft" aria-hidden><span>B</span><span>C</span><span>M</span><span>X</span><span>X20+</span></div>
      <p className="mt-5"><b>{x >= 1.05 ? `${x >= 10 ? Math.round(x).toLocaleString("en-US") : x.toFixed(1)} times` : x >= 0.95 ? "The same strength as" : `${Math.round(1 / x)} times weaker than`}</b> {x >= 1.05 ? "stronger than a C1 flare." : "a C1 flare."}</p>
      <p className="mt-3"><b>Radio impact: {r[1]}.</b> <span className="text-soft">{r[2]}</span></p></div>
  </div>;
}

const SPOTS = [{ x: 39, y: 57, t: "Where opposites touch", d: "White and black press together here. This boundary stores energy, and the AI measures the field along it." }, { x: 51, y: 68, t: "Field pointing toward us", d: "The white core of the region. The field is so strong that the image can't show its full strength." }, { x: 64.5, y: 34, t: "Field pointing away", d: "The black areas have the opposite direction. A region needs both to build loops." }, { x: 84, y: 82, t: "Quieter surface", d: "Grey means a weak field. Without strong opposites nearby, a big flare here is very unlikely." }];
function Region() {
  const [i, set] = useState(0); const [pic, setPic] = useState<"magnetogram" | "continuum" | "94">("magnetogram"); const id = "12673_2017_09_05_12_02_01_0";
  return <div className="grid items-center gap-8 md:grid-cols-2"><div><div className="relative mx-auto max-w-[460px]"><img src={`/examples/${id}/${pic}-now.jpg`} width="256" height="256" loading="lazy" className="w-full rounded-xl" alt={`Region 12673, ${pic === "magnetogram" ? "magnetic field" : pic === "94" ? "hottest gas" : "visible light"}`} />
    {SPOTS.map((s, n) => <button key={s.t} type="button" aria-label={s.t} aria-pressed={n === i} onClick={() => set(n)} className="absolute grid h-11 w-11 -translate-x-1/2 -translate-y-1/2 place-items-center" style={{ left: `${s.x}%`, top: `${s.y}%` }}><span className={`block rounded-full border-[3px] ${n === i ? "h-8 w-8 border-amber" : "h-6 w-6 border-ion bg-deep/60"}`} /></button>)}</div>
    <div className="mt-4 flex justify-center"><Choice label="Choose an image" value={pic} onChange={setPic} options={[{ v: "magnetogram", t: "Magnetic field" }, { v: "continuum", t: "Visible light" }, { v: "94", t: "Hottest gas" }]} /></div></div>
    <div aria-live="polite"><h3 className="text-2xl">{SPOTS[i].t}</h3><p className="copy mt-3">{SPOTS[i].d}</p><p className="copy mt-4 text-base">Select the other circles to compare. This is region 12673, photographed about ten minutes before the forecast window that contained its giant flare.</p></div></div>;
}

export default function Explore() {
  const [k, set] = useState(0); const [q, setQ] = useState("");
  const words = Object.values(GLOSSARY).filter(([a, b]) => (a + b).toLowerCase().includes(q.toLowerCase())).sort((a, b) => a[0].localeCompare(b[0]));
  return <Page title="Explore the Sun" lead="The Sun looks steady, but its surface is a churning magnetic storm. Here's how that storm turns into a flare.">
    <Block title="How a flare forms" intro="Four stages, from calm to flash. Select each one.">
      <div className="grid items-center gap-8 md:grid-cols-2"><div className="rounded-xl bg-deep p-4"><Loops k={k} /></div><div>
        <ol className="grid grid-cols-2 gap-2">{STAGES.map((s, n) => <li key={s.t}><button type="button" aria-current={n === k ? "step" : undefined} onClick={() => set(n)} className={`min-h-12 w-full rounded-lg px-4 text-left font-semibold ${n === k ? "bg-amber text-[#1c1100]" : "bg-panel hover:bg-[#1a2b57]"}`}>{n + 1}. {s.t}</button></li>)}</ol>
        <p aria-live="polite" className="mt-5 min-h-28 text-lg">{STAGES[k].d}</p></div></div>
      <p className="copy mt-3 text-[.95rem]">Simplified drawing, not to scale.</p>
    </Block>
    <Block title="How strong is strong?" intro={<>Scientists rank flares by <Term k="flux">X-ray brightness</Term> using <Term k="classes">letters</Term>. Slide from a small flare to a giant.</>}><Simulator /><p className="copy mt-4 text-base"><b className="text-amber">This is a learning tool, not a forecast.</b> The glow is illustrative. Radio effects follow <a className="link" href="https://www.swpc.noaa.gov/noaa-scales-explanation">NOAA's radio blackout scale</a>.</p></Block>
    <Block title="Look inside an active region" intro={<>Most big flares start in an <Term k="region">active region</Term>. This is a real one.</>}><Region /></Block>
    <Block title="Solar words, in plain English" id="words"><label className="block max-w-md font-medium">Search the glossary<input type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Try “magnetogram”" className="mt-2 block h-12 w-full rounded-lg border border-[#4a5f95] bg-deep px-4 text-ink placeholder:text-[#8fa3d1]" /></label>
      <dl className="mt-7 grid gap-x-12 gap-y-6 md:grid-cols-2">{words.map(([t, d]) => <div key={t}><dt className="text-lg font-semibold text-amber">{t}</dt><dd className="copy text-base">{d}</dd></div>)}</dl>{!words.length && <p className="copy">No match for "{q}". Try a shorter word.</p>}</Block>
  </Page>;
}
