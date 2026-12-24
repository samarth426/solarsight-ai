import { useState } from "react";
import { goes, pct, times, useData, type Example, type Site } from "../data";
import { FluxScale, Term } from "../ui";

const VIEWS = {
  loops: { t: "Glowing loops", src: "sun-171", fade: 82, x: 65, y: 60.6, cap: "Gas at about 600,000 °C tracing magnetic loops. 5 September 2017, 14:37 UTC." },
  visible: { t: "Visible light", src: "sun-visible", fade: 95, x: 67.4, y: 63, cap: "What your eyes would see through a safe filter: dark sunspots. 5 September 2017, 11:45 UTC." },
  magnetic: { t: "Magnetism", src: "sun-magnetic", fade: 95, x: 67.2, y: 63, cap: "The magnetic field. White points toward us, black points away. 5 September 2017, 11:45 UTC." },
  flare: { t: "One day later", src: "sun-flare", fade: 78, x: 71.4, y: 60.2, cap: "The flare. It was so bright that it overloaded the camera and left a streak. 6 September 2017, 12:13 UTC." },
} as const;

export default function Home() {
  const [v, set] = useState<keyof typeof VIEWS>("loops"); const [touched, touch] = useState(false); const s = VIEWS[v];
  const { data: ex } = useData<Example[]>("examples"); const { data: site } = useData<Site>("site"); const big = ex?.[0];
  return (
    <>
      <section className="overflow-hidden bg-deep">
        <div className="mx-auto grid max-w-6xl items-center gap-x-10 px-5 pt-12 sm:px-8 lg:min-h-[640px] lg:grid-cols-[1fr_1.05fr] lg:pt-0">
          <div className="relative z-10 lg:py-16">
            <h1 className="text-[2.6rem] leading-[1.04] sm:text-6xl">Can AI see a solar flare coming?</h1>
            <p className="lead mt-6">SolarSight reads NASA images of the Sun and estimates the strongest <Term k="flare">solar flare</Term> of the next 24 hours. Explore how it works, and where it fails.</p>
            <div className="mt-8 flex flex-wrap gap-3"><a className="btn btn-main" href="#/predict">Try to beat the AI</a><a className="btn btn-quiet" href="#/explore">What is a solar flare?</a></div>
          </div>
          <figure className="relative mx-auto w-full max-w-[640px] pb-10 lg:-mr-16 lg:w-[112%] lg:max-w-none lg:py-8">
            <div className="relative aspect-square">
              <img key={s.src} src={`/sun/${s.src}.webp`} srcSet={`/sun/${s.src}-640.webp 640w, /sun/${s.src}.webp 1100w`} sizes="(min-width:1024px) 640px, 95vw" width="1100" height="1100" fetchPriority="high" className="sun h-full w-full" style={{ maskImage: `radial-gradient(closest-side, #000 ${s.fade}%, transparent ${Math.min(100, s.fade + 14)}%)` }} alt={`The full Sun. ${s.cap}`} />
              <span aria-hidden className={`absolute block rounded-full border-2 border-ion ${touched ? "" : "pulse"}`} style={{ left: `${s.x}%`, top: `${s.y}%`, width: "15%", height: "15%", marginLeft: "-7.5%", marginTop: "-7.5%" }} />
              <span className="absolute hidden whitespace-nowrap rounded bg-deep/80 px-2 py-0.5 text-sm font-semibold text-ion sm:block" style={{ left: `${s.x - 7}%`, top: `${s.y + 8.5}%` }}>Region 12673</span>
            </div>
            <figcaption className="relative z-10 -mt-3">
              <div role="group" aria-label="Choose a view of the Sun" className="flex flex-wrap gap-2">{(Object.keys(VIEWS) as (keyof typeof VIEWS)[]).map((k) => <button key={k} type="button" aria-pressed={k === v} onClick={() => { set(k); touch(true); }} className={`min-h-11 rounded-full border px-4 text-[.95rem] font-medium ${k === v ? "border-amber bg-amber text-[#1c1100]" : "border-[#4a5f95] bg-deep/70 hover:bg-[#1a2b57]"}`}>{VIEWS[k].t}</button>)}</div>
              <p aria-live="polite" className="mt-3 min-h-12 max-w-[56ch] text-[.95rem] leading-snug text-soft">{s.cap}</p>
            </figcaption>
          </figure>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-5 py-20 sm:px-8">
        <h2 className="max-w-[24ch] text-3xl sm:text-4xl">The morning before that flare, what did the AI say?</h2>
        <div className="mt-8 grid items-start gap-10 lg:grid-cols-[1.35fr_1fr]">
          <div>
            {big && <><FluxScale pred={big.forecast.flux} low={big.forecast.low} high={big.forecast.high} actual={big.actual} />
              <p className="copy -mt-1 text-base">Flare strength, from quiet to X. Each letter is ten times stronger than the last. The blue box is the AI's likely range.</p></>}
          </div>
          <div className="space-y-4">
            <p><b className="text-amber">It saw danger.</b> <span className="text-soft">The AI raised its highest risk flag for this region.</span></p>
            <p><b className="text-amber">It underestimated the size.</b> <span className="text-soft">It forecast {big ? goes(big.forecast.flux) : "an M-class flare"}. The real flare was far stronger, at {big ? goes(big.actual) : "X-class"} on this dataset's scale, and outside the likely range.</span></p>
            <p className="text-soft">That's the pattern across all our tests: useful for spotting risky regions, weak at sizing the giants.</p>
            <a className="link inline-block" href="#/predict">See more cases, including its worst mistakes</a>
          </div>
        </div>
      </section>

      <section className="border-y border-line bg-panel/60"><div className="mx-auto grid max-w-6xl gap-10 px-5 py-16 sm:px-8 md:grid-cols-3">
        <div><h2 className="text-xl">Why flares matter</h2><p className="copy mt-3 text-base">Strong flares can disrupt radio signals on the sunlit side of Earth within minutes. Earlier warning helps people prepare.</p><a className="link mt-3 inline-block" href="#/impact">How the Sun affects us</a></div>
        <div><h2 className="text-xl">What the AI looks at</h2><p className="copy mt-3 text-base">Twelve images of one <Term k="region">active region</Term>: its light, its heat and its <Term k="magnetogram">magnetic field</Term>. It learned from {site ? site.n_train.toLocaleString("en-US") : "thousands of"} past examples.</p><a className="link mt-3 inline-block" href="#/how">Follow an image through the AI</a></div>
        <div><h2 className="text-xl">How well it does</h2><p className="copy mt-3 text-base">{site ? <>On regions it had never seen, its typical forecast was off by about {times(site.test[site.final].log_mae)} times. A <Term k="baseline">simple guess</Term> was off by about {times(site.test[site.baseline].log_mae)} times. It flagged {site.m_class.watch.hits} of {site.m_class.watch.hits + site.m_class.watch.misses} major-flare cases, but only {pct(site.m_class.watch.precision)} of its flags were right.</> : "Loading the results…"}</p><a className="link mt-3 inline-block" href="#/results">See every result, good and bad</a></div>
      </div></section>
    </>
  );
}
