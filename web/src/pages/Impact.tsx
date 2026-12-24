import { useState } from "react";
import { Block, Page, Term } from "../ui";

const SYS = [
  { t: "Radio", from: "The flare itself", time: "about 8 minutes", what: "X-rays from a strong flare change the upper atmosphere on Earth's sunlit side. Shortwave radio, used by ships and aircraft over oceans, can fade or cut out.", us: "The closest link. Flare strength is exactly what SolarSight estimates, and NOAA's radio scale is based on it. We don't forecast blackouts themselves." },
  { t: "GPS and navigation", from: "Flares and later storms", time: "minutes to days", what: "Satellite signals pass through the upper atmosphere. When the Sun disturbs it, positions can become less accurate or signals can drop.", us: "We don't predict navigation errors. They depend on conditions near Earth that our images don't show." },
  { t: "Satellites", from: "Particles and later storms", time: "tens of minutes to days", what: "Fast particles can upset electronics. Solar storms can heat and swell the upper atmosphere, which drags on low satellites.", us: "We don't predict satellite problems. Our model sees sunspot regions, not particles or satellites." },
  { t: "Power grids", from: "Eruptions of solar gas", time: "about 1 to 3 days", what: "Huge clouds of solar gas, called coronal mass ejections, can shake Earth's magnetic field and drive currents through long power lines.", us: "We don't predict grid problems. Those come from eruptions, not from the flare's X-rays, and SolarSight doesn't track eruptions." },
  { t: "Space travel", from: "Fast particles", time: "tens of minutes to hours", what: "Astronauts outside Earth's magnetic shield can be exposed to dangerous radiation, so crews need time to reach shelter.", us: "We don't predict radiation. Knowing which regions look risky is only one piece of that puzzle." },
];
export default function Impact() {
  const [i, set] = useState(0); const s = SYS[i];
  return <Page title="Why watch the Sun?" lead="We rely on radio, satellites and power lines, and the Sun can disturb all of them. Better flare forecasts are one part of being ready.">
    <Block title="What can the Sun affect?" intro="Choose a system. We separate what science knows from what SolarSight can say.">
      <div role="group" aria-label="Choose a system" className="flex flex-wrap gap-2">{SYS.map((x, n) => <button key={x.t} type="button" aria-pressed={n === i} onClick={() => set(n)} className={`min-h-12 rounded-lg px-5 font-semibold ${n === i ? "bg-amber text-[#1c1100]" : "bg-panel hover:bg-[#1a2b57]"}`}>{x.t}</button>)}</div>
      <div aria-live="polite" className="mt-8">
        <div className="flex items-center gap-4" role="img" aria-label={`${s.from}, reaching Earth in ${s.time}`}><img src="/sun/sun-171-640.webp" width="84" height="84" alt="" className="sun h-21 w-21" style={{ clipPath: "circle(47%)" }} /><div className="relative h-1 flex-1 rounded bg-gradient-to-r from-amber to-ion"><span className="absolute -top-9 left-1/2 w-full -translate-x-1/2 text-center text-[.95rem] font-semibold">{s.from}</span><span className="absolute left-1/2 top-3 w-full -translate-x-1/2 text-center text-[.95rem] text-soft">arrives in {s.time}</span></div><span aria-hidden className="h-10 w-10 shrink-0 rounded-full bg-[radial-gradient(circle_at_30%_30%,#9be0ff,#2b7fd0_55%,#12366e)]" /></div>
        <div className="mt-12 grid gap-10 md:grid-cols-2"><div><h3 className="text-xl text-amber">What science knows</h3><p className="copy mt-2">{s.what}</p></div><div><h3 className="text-xl text-ion">What SolarSight can say</h3><p className="copy mt-2">{s.us}</p></div></div></div>
      <p className="copy mt-8 text-[.95rem]">Travel times are typical values. Sizes and distances aren't to scale. Learn more from <a className="link" href="https://www.swpc.noaa.gov/impacts">NOAA</a>.</p>
    </Block>
    <Block title="So what could this be useful for?"><div className="copy space-y-4"><p>SolarSight is best at sorting quiet regions from risky ones. A tool like it could help researchers decide which regions deserve a closer look.</p><p>It isn't ready for real decisions. It misses some major flares, raises many <Term k="falsepos">false alarms</Term>, and underestimates the giants. It would need current, calibrated data and independent testing first.</p></div><div className="mt-6 flex flex-wrap gap-3"><a className="btn btn-main" href="#/results">See how well it does</a><a className="btn btn-quiet" href="#/how">See how it works</a></div></Block>
  </Page>;
}
