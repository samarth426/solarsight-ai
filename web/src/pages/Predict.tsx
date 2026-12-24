import { useMemo, useState } from "react";
import { CartesianGrid, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { API, COLOR, FLAGS, api, goes, letter, pct, times, useData, when, type Case, type Cls, type Example, type Forecast, type Site } from "../data";
import { Block, Choice, FluxScale, Loading, More, Page, Term } from "../ui";

const CLASSES: { v: Cls; t: string }[] = [{ v: "Quiet", t: "Quiet: no flare" }, { v: "B", t: "B: tiny" }, { v: "C", t: "C: small" }, { v: "M", t: "M: strong" }, { v: "X", t: "X: extreme" }];
const PICS = [["magnetogram-now", "Magnetic field", "White and black mark opposite directions. Look for places where they touch."], ["94-now", "Hottest gas", "Gas at millions of degrees. Bright knots mean stored energy."], ["171-now", "Glowing loops", "Gas following magnetic loops."], ["continuum-now", "Visible light", "Dark sunspots."]] as const;
const MEASURE: Record<string, string> = { "magnetogram@T-10min:flux": "Total magnetic field", "magnetogram@T-10min:pil": "Field where opposites touch", "94:hot_spot": "Hottest gas", "131:hot_spot": "Flare-hot plasma" };

export default function Predict() {
  const { data: ex, error } = useData<Example[]>("examples"); const { data: site } = useData<Site>("site");
  const [i, setI] = useState(0); const [guess, setGuess] = useState<Record<string, Cls>>({});
  if (!ex) return <Page title="Would you have seen it coming?" lead="Loading real cases from the test set."><Loading error={error} /></Page>;
  const e = ex[i], g = guess[e.id], done = ex.filter((x) => guess[x.id]);
  const you = done.filter((x) => guess[x.id] === letter(x.actual)).length, ai = done.filter((x) => letter(x.forecast.flux) === letter(x.actual)).length;
  return (
    <Page title="Would you have seen it coming?" lead={<>These are real sunspot regions from the <Term k="testset">test set</Term>. Study the images, make your call, then see what the AI said and what the Sun did.</>}>
      <div role="group" aria-label="Choose a case" className="mt-10 flex gap-3 overflow-x-auto pb-3">{ex.map((x, n) => <button key={x.id} type="button" aria-pressed={n === i} onClick={() => setI(n)} className={`relative shrink-0 overflow-hidden rounded-lg border-2 ${n === i ? "border-amber" : "border-transparent opacity-70 hover:opacity-100"}`}>
        <img src={`/examples/${x.id}/171-now.jpg`} width="92" height="92" alt={`Case ${n + 1}, region ${x.region}`} /><span className="absolute bottom-0 left-0 right-0 bg-deep/85 py-0.5 text-sm font-semibold">Case {n + 1}{guess[x.id] ? " ✓" : ""}</span></button>)}</div>

      <div className="mt-6 grid gap-8 lg:grid-cols-[1.15fr_1fr]">
        <div>
          <p className="text-soft">Region {e.region}. The forecast window opened on {when(e.start)} and lasted 24 hours.</p>
          <div className="mt-4 grid grid-cols-2 gap-4">{PICS.map(([f, t, d]) => <figure key={f}><img src={`/examples/${e.id}/${f}.jpg`} width="256" height="256" loading="lazy" className="w-full rounded-lg bg-black" alt={`${t} of region ${e.region}`} /><figcaption className="mt-2 text-[.95rem] leading-snug text-soft"><b className="text-ink">{t}.</b> {d}</figcaption></figure>)}</div>
        </div>
        <div className="lg:sticky lg:top-24 lg:self-start">
          {!g ? <div>
            <h2 className="text-2xl">What's your call?</h2><p className="copy mt-2">What was the strongest flare in the next 24 hours?</p>
            <div className="mt-5 grid gap-2.5">{CLASSES.map((c) => <button key={c.v} type="button" onClick={() => setGuess({ ...guess, [e.id]: c.v })} className="flex min-h-13 items-center gap-3 rounded-lg border border-[#4a5f95] px-4 text-left font-medium hover:bg-[#1a2b57]"><span aria-hidden className="h-4 w-4 rounded-full" style={{ background: COLOR[c.v] }} />{c.t}</button>)}</div>
          </div> : <Answer key={e.id} e={e} g={g} next={i < ex.length - 1 ? () => { setI(i + 1); } : undefined} site={site} />}
          {done.length > 0 && <p aria-live="polite" className="mt-6 rounded-lg bg-panel px-4 py-3">Right class so far: <b>you {you}</b>, <b className="text-ion">AI {ai}</b>, out of {done.length}.</p>}
        </div>
      </div>
      <More label="How were these cases chosen?"><p>By a fixed rule, not by hand: the largest flare in the test set, plus the AI's best and worst forecast in the X, M, C and quiet groups. So the AI looks both better and worse here than usual. This one is "{e.note}". Your score against it is for fun, not a scientific comparison.</p></More>

      <AllCases site={site} />
      <Upload />
    </Page>
  );
}

function Answer({ e, g, next, site }: { e: Example; g: Cls; next?: () => void; site?: Site }) {
  const [heat, setHeat] = useState(false); const f = e.forecast, right = g === letter(e.actual), max = Math.max(...e.occlusion.flat(), 1e-6);
  const gap = Math.log10(f.flux) - Math.log10(e.actual), quiet = e.actual < 1e-8;
  return <div aria-live="polite">
    <h2 className="text-2xl">{right ? "You got it." : "Not this time."} It was {quiet ? "quiet" : goes(e.actual)}.</h2>
    <FluxScale pred={f.flux} low={f.low} high={f.high} actual={e.actual} />
    <ul className="space-y-2.5">
      <li><b className="text-ion">AI forecast: {goes(f.flux)}.</b> <span className="text-soft">{quiet ? (f.flux < 1e-8 ? "It also expected a quiet day." : "No flare was recorded, so this was a false scare.") : Math.abs(gap) < 0.15 ? "Very close to what happened." : `About ${times(gap)} times too ${gap < 0 ? "weak" : "strong"}.`}</span></li>
      <li><b>Risk flag: {FLAGS[f.alert]}.</b> <span className="text-soft">{f.alert === 0 ? "The AI saw little chance of a major (M or X) flare." : `In testing, ${site ? pct(site.m_class[f.alert === 2 ? "warning" : "watch"].precision) : "about half"} of samples ${f.alert === 2 ? "with this flag" : "flagged Elevated or higher"} had a major flare.`}</span></li>
      <li><b>Likely range: {goes(f.low)} to {goes(f.high)}.</b> <span className="text-soft">{e.actual >= f.low * 0.999 && e.actual <= f.high * 1.001 ? "The real value fell inside." : "The real value fell outside. This happens more often than it should."}</span></li>
    </ul>
    <div className="mt-5 flex flex-wrap gap-3">{next && <button type="button" className="btn btn-main" onClick={next}>Next case</button>}<Live id={e.id} saved={f} /></div>
    <More label="What stood out in this region?">
      <p>How this region compares with the {site?.n_train.toLocaleString("en-US") ?? "training"} training samples. 50 is typical and 100 is the most extreme.</p>
      <ul className="space-y-2.5">{Object.entries(f.percentiles).map(([k, v]) => <li key={k}><div className="flex justify-between text-[.95rem]"><span>{MEASURE[k] ?? k}</span><b className="text-ink">{v === null ? "missing" : Math.round(v)}</b></div><div className="mt-1 h-2 rounded-full bg-[#22356a]"><div className="h-2 rounded-full bg-ion" style={{ width: `${v ?? 0}%` }} /></div></li>)}</ul>
      <p>These describe the region. They don't prove what caused the forecast.</p>
    </More>
    <More label="Where did the neural network look?">
      <button type="button" aria-pressed={heat} onClick={() => setHeat(!heat)} className="btn btn-quiet !min-h-11">{heat ? "Hide the heat map" : "Show the heat map"}</button>
      <div className="relative mt-2 aspect-square max-w-[320px] overflow-hidden rounded-lg"><img src={`/examples/${e.id}/magnetogram-now.jpg`} className="h-full w-full" alt="Magnetic field of this region" />{heat && <div aria-hidden className="absolute inset-0 grid grid-cols-8 blur-[7px]">{e.occlusion.flat().map((v, n) => <span key={n} style={{ background: `rgba(255,122,48,${0.8 * Math.max(0, v) / max})` }} />)}</div>}</div>
      <p>We hid one patch at a time and watched the forecast. Orange patches lowered it most when hidden. This shows what the network uses, not what causes flares.</p>
    </More>
    <More label="Technical details"><p>Decision trees said {goes(f.tree_flux)} and the neural network said {goes(f.cnn_flux)}. The forecast averages them on a log scale: {f.flux.toExponential(2)} W/m². The major-flare score is {f.p_mclass.toFixed(3)}, from separate classifiers, so the flag can disagree with the forecast. The range targets 80% of outcomes. {f.inputs_present} of 12 input images were available.</p></More>
  </div>;
}

function Live({ id, saved }: { id: string; saved: Forecast }) {
  const [s, set] = useState<{ st: "idle" | "run" | "ok" | "off"; msg?: string }>({ st: "idle" });
  const go = async () => {
    set({ st: "run" }); const t = performance.now();
    try { const r = await api<Forecast>(`/forecast/example/${id}`, { method: "POST" }); const same = Math.abs(Math.log10(r.flux) - Math.log10(saved.flux)) < 0.01;
      set({ st: "ok", msg: `The live model just answered ${goes(r.flux)} in ${((performance.now() - t) / 1000).toFixed(1)} seconds${same ? ", matching the saved result." : `. The saved result is ${goes(saved.flux)}.`}` });
    } catch { set({ st: "off", msg: "The live model server isn't answering right now. The forecast above is a saved result from the same model." }); }
  };
  return <><button type="button" className="btn btn-quiet" disabled={s.st === "run"} onClick={go}>{s.st === "run" ? "Running the model…" : "Run the model live"}</button>
    <p role="status" className="basis-full text-[.95rem] text-soft">{s.st === "run" ? "The free server sleeps when nobody is using it. Waking it can take a minute or more." : s.msg ?? "The forecast shown was saved earlier by the same model."}</p></>;
}

const TICKS = [-9, -7, -6, -5, -4, -3], tick = (v: number) => ({ "-9": "Quiet", "-7": "B1", "-6": "C1", "-5": "M1", "-4": "X1", "-3": "X10" } as Record<string, string>)[String(v)] ?? "";
function AllCases({ site }: { site?: Site }) {
  const { data, error } = useData<Case[]>("cases"); const [cls, setCls] = useState<Cls | "All">("All"); const [view, setView] = useState<"ai" | "simple">("ai"); const [pick, setPick] = useState<Case | null>(null);
  const pts = useMemo(() => (data ?? []).filter((c) => cls === "All" || c.cls === cls).map((c) => ({ ...c, x: Math.log10(c.actual), y: view === "ai" ? Math.log10(c.pred) : Math.log10(5.294e-7) })), [data, cls, view]);
  const err = pts.length ? pts.reduce((s, p) => s + Math.abs(p.x - p.y), 0) / pts.length : 0;
  return <Block title={`All ${data?.length ?? 886} test cases at once`} intro="Each dot is one region on one day. Dots on the dashed line are perfect forecasts. Dots below it were stronger than forecast. Click a dot to inspect it.">
    {!data ? <Loading error={error} /> : <>
      <div className="flex flex-wrap items-center justify-between gap-4"><Choice label="Which flares to show" value={cls} onChange={(v) => { setCls(v); setPick(null); }} options={[{ v: "All", t: "All" }, { v: "Quiet", t: "Quiet" }, { v: "B", t: "B" }, { v: "C", t: "C" }, { v: "M", t: "M" }, { v: "X", t: "X" }]} /><Choice label="Which forecast to show" value={view} onChange={setView} options={[{ v: "ai", t: "AI forecast" }, { v: "simple", t: "Simple guess" }]} /></div>
      <p aria-live="polite" className="mt-4">{pts.length} cases. The {view === "ai" ? "AI" : "simple guess"} is off by about <b className="text-amber">{times(err)} times</b> on a typical one.</p>
      <div className="mt-4 grid gap-6 lg:grid-cols-[1.6fr_1fr]">
        <div className="h-[420px] rounded-xl bg-panel p-3 pr-5" role="img" aria-label={`Scatter chart of ${pts.length} cases: actual flare strength against ${view === "ai" ? "AI forecast" : "simple guess"}`}><ResponsiveContainer><ScatterChart margin={{ top: 10, right: 10, bottom: 24, left: 8 }}><CartesianGrid stroke="#2a3b68" />
          <XAxis type="number" dataKey="x" domain={[-9.2, -2.8]} ticks={TICKS} tickFormatter={tick} stroke="#8fa3d1" tick={{ fill: "#b4c2e2", fontSize: 14 }} label={{ value: "What happened", position: "insideBottom", offset: -14, fill: "#b4c2e2" }} />
          <YAxis type="number" dataKey="y" domain={[-9.2, -2.8]} ticks={TICKS} tickFormatter={tick} width={56} stroke="#8fa3d1" tick={{ fill: "#b4c2e2", fontSize: 14 }} label={{ value: "Forecast", angle: -90, position: "insideLeft", fill: "#b4c2e2" }} />
          <ReferenceLine segment={[{ x: -9, y: -9 }, { x: -3, y: -3 }]} stroke="#ffffff" strokeDasharray="5 5" />
          <Tooltip cursor={false} content={({ payload }) => { const c = payload?.[0]?.payload as Case | undefined; return c ? <div className="rounded-lg border border-[#4a5f95] bg-[#1a2b57] px-3 py-2 text-[.95rem]"><b>Region {c.region}</b><br />Happened: {goes(c.actual)}<br />{view === "ai" ? "AI" : "Simple guess"}: {goes(view === "ai" ? c.pred : 5.294e-7)}</div> : null; }} />
          <Scatter data={pts} fill={view === "ai" ? "#56c4ff" : "#9fb0d8"} fillOpacity={0.6} isAnimationActive={false} onClick={(p: any) => setPick(p.payload ?? p)} style={{ cursor: "pointer" }} /></ScatterChart></ResponsiveContainer></div>
        <div className="self-center">{pick ? <div aria-live="polite"><h3 className="text-xl">Region {pick.region}</h3><p className="text-soft">Window opened {when(pick.start)}</p><FluxScale pred={pick.pred} low={pick.low} high={pick.high} actual={pick.actual} /><p className="text-soft">Risk flag: <b className="text-ink">{FLAGS[pick.flag]}</b>. {pick.inputs} of 12 images available.</p></div>
          : <p className="copy">{cls === "X" ? "Every X-class flare sits below the line. The AI underestimates all the giants." : cls === "Quiet" ? "Quiet days have no measured strength. The dataset gives them a placeholder value, so they form a column on the left." : "Try switching to X, or to the simple guess, and watch how the pattern changes."}</p>}</div>
      </div>
      <More label="What are we comparing with?"><p>The simple guess always predicts {goes(5.294e-7)}, the middle value of the training set. It never looks at an image. "Off by" uses the average error in powers of ten, turned back into a multiplier.{site && ` Across the full test set that error is ${site.test[site.final].log_mae.toFixed(3)} for the AI and ${site.test[site.baseline].log_mae.toFixed(3)} for the simple guess.`}</p></More></>}
  </Block>;
}

function Upload() {
  const [files, setFiles] = useState<File[]>([]); const [s, set] = useState<{ st: "idle" | "run" | "ok" | "bad"; r?: Forecast & { files_used: number }; msg?: string }>({ st: "idle" });
  const go = async () => { set({ st: "run" }); const b = new FormData(); files.forEach((f) => b.append("files", f, f.name));
    try { set({ st: "ok", r: await api("/forecast/upload", { method: "POST", body: b }) }); } catch (e) { const m = (e as Error).message; set({ st: "bad", msg: /fetch|network|abort|timed/i.test(m) ? "The live model server isn't answering right now, and uploads need it. Try again in a minute." : m }); } };
  return <Block title="Use your own images" intro={<>For researchers with <a className="link" href="https://i4ds.github.io/SDOBenchmark/">SDOBenchmark</a> images. Choose 256×256 images of one region and keep their original names, such as 2017-09-05T115000__magnetogram.jpg. Missing channels are fine.</>}>
    <div className="flex flex-wrap items-center gap-3"><label className="btn btn-quiet cursor-pointer focus-within:outline-3 focus-within:outline-ion">Choose images<input type="file" multiple accept="image/jpeg,image/png" className="sr-only" onChange={(e) => { setFiles([...(e.target.files ?? [])]); set({ st: "idle" }); }} /></label>
      <button type="button" className="btn btn-main" disabled={!files.length || s.st === "run"} onClick={go}>{s.st === "run" ? "Running the model…" : "Get a forecast"}</button><span className="text-soft">{files.length ? `${files.length} image${files.length > 1 ? "s" : ""} chosen` : "No images chosen"}</span></div>
    <div role="status" className="mt-4 max-w-2xl">{s.st === "run" && <p className="text-soft">Waking the free server can take a minute or more.</p>}{s.st === "bad" && <p className="text-amber">{s.msg}</p>}{s.r && <><FluxScale pred={s.r.flux} low={s.r.low} high={s.r.high} /><p>Forecast {goes(s.r.flux)}, risk flag {FLAGS[s.r.alert]}, from {s.r.files_used} images.</p>{s.r.warning && <p className="mt-2 text-amber">{s.r.warning}</p>}</>}</div>
    <More label="What happens to my images?"><p>They go to our model server at {new URL(API).host}, are used for one forecast in memory, and aren't saved by our code.</p></More>
  </Block>;
}
