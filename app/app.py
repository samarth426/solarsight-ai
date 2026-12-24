"""SolarSight AI dashboard. Run: streamlit run app/app.py"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import altair as alt, numpy as np, pandas as pd, streamlit as st
from PIL import Image
from solarsight.data import CHANNELS, INPUT_NAMES, RESULTS, read_image
from solarsight.metrics import goes_class
from solarsight.predict import forecast, load_calibration, load_models, occlusion_map

BLUE, ORANGE, GREY, GRID = "#338ced", "#e76624", "#9c9c9c", "#303030"
EXAMPLES = Path(__file__).parent / "examples"
ORDER = ["Quiet", "B", "C", "M", "X"]
st.set_page_config("SolarSight AI", "☀️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.2rem;max-width:1200px} h1{letter-spacing:.06em;font-size:2rem!important;margin-bottom:0}
[data-testid=stMetric]{background:#191919;border:1px solid #303030;border-radius:6px;padding:.8rem 1rem}
</style>""", unsafe_allow_html=True)


@st.cache_data
def results():
    return json.loads((RESULTS / "metrics.json").read_text()), pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["start", "end"])


@st.cache_data
def example(i):
    return {n: read_image(EXAMPLES / i / f"{n}.jpg") for n in INPUT_NAMES}


@st.cache_resource(show_spinner="Loading the trained models")
def warm_up():
    load_models(); load_calibration()


@st.cache_data(max_entries=32, show_spinner="Running the trained models")
def run_forecast(sample):
    return forecast(sample)


@st.cache_data(max_entries=16, show_spinner="Hiding one patch at a time")
def run_occlusion(sample):
    return occlusion_map(sample)


def style(chart, height=320):
    return chart.properties(height=height).configure(background="#191919", padding=14).configure_view(stroke=None).configure_axis(
        gridColor=GRID, domainColor="#474747", tickColor="#474747", labelColor=GREY, titleColor=GREY, titleFontWeight="normal").configure_legend(
        labelColor="#efefef", titleColor=GREY, orient="top", title=None)


def show(chart, height=320):
    st.altair_chart(style(chart, height), width="stretch", theme=None)


def parse_uploads(files):
    """SDOBenchmark names: 2017-09-05T115000__magnetogram.jpg"""
    items, sample = [], {}
    for f in files:
        m = re.search(r"(\d{4}-\d\d-\d\dT\d{6})__(\w+)\.(jpe?g|png)$", f.name)
        if not m or m[2] not in CHANNELS:
            raise ValueError(f"'{f.name}' does not follow the pattern 2017-09-05T115000__magnetogram.jpg with a known channel.")
        items.append((pd.to_datetime(m[1], format="%Y-%m-%dT%H%M%S"), m[2], f))
    last, used = max(t for t, _, _ in items), 0
    for t, ch, f in items:
        h = (last - t).total_seconds() / 3600
        key = f"{ch}@T-10min" if h < 0.5 else f"{ch}@T-12h" if abs(h - 11.83) < 0.5 else None
        if key in INPUT_NAMES:
            sample[key] = read_image(f); used += 1
    return sample, used, last


def show_forecast(sample, truth=None):
    try:
        warm_up()
        r = run_forecast(sample)
    except (ValueError, FileNotFoundError) as e:
        st.error(str(e)); return
    if r["warning"]:
        st.warning(r["warning"])
    c = st.columns(4)
    c[0].metric("Predicted 24 h peak flux", goes_class(r["flux"]), f"{r['flux']:.1e} W/m²", delta_color="off", delta_arrow="off")
    c[1].metric("Nominal 80% range", f"{goes_class(r['low'])} – {goes_class(r['high'])}")
    c[2].metric("M/X-class risk flag", ["Low", "Elevated", "High"][r["alert"]], f"model score {r['p_mclass']:.2f}", delta_color="off", delta_arrow="off")
    if truth is not None:
        c[3].metric("What happened", goes_class(truth), f"{truth:.1e} W/m²", delta_color="off", delta_arrow="off")
    else:
        c[3].metric("Inputs supplied", f"{r['inputs_present']} of {len(INPUT_NAMES)}")
    st.caption(f"Trees say {goes_class(r['tree_flux'])}, CNN says {goes_class(r['cnn_flux'])}; the forecast is their average on a log scale. "
               "The flag comes from separate classifiers, so it can disagree with the predicted peak.")
    w = R["m_class"]
    st.caption(f"**Elevated** is sensitive: on the test set {w['watch']['precision']:.0%} of flagged samples had an M or X flare. **High** is stricter: {w['warning']['precision']:.0%}. "
               "These are research outputs, not official space-weather warnings.")
    keys = [k for k in ("magnetogram@T-10min", "131@T-10min", "171@T-10min", "continuum@T-10min") if sample.get(k) is not None]
    titles = {"magnetogram": "Magnetogram: field polarity", "131": "131 Å: flare-hot plasma", "171": "171 Å: coronal loops", "continuum": "Continuum: sunspots"}
    for col, k in zip(st.columns(4), keys):
        col.image(sample[k], caption=titles[k.split("@")[0]], width="stretch")
    known = {k: v for k, v in r["percentiles"].items() if v is not None}
    if known:
        names = {"magnetogram@T-10min:flux": "Total magnetic field", "magnetogram@T-10min:pil": "Field where polarities touch", "94:hot_spot": "Brightest 94 Å area", "131:hot_spot": "Brightest 131 Å area"}
        st.markdown("**How this region compares with the training regions**")
        d = pd.DataFrame([{"Measurement": names[k], "Percentile": v} for k, v in known.items()])
        show(alt.Chart(d).mark_bar(color=BLUE, cornerRadiusEnd=4, size=16).encode(y=alt.Y("Measurement", sort=None, title=None, axis=alt.Axis(labelLimit=220)), x=alt.X("Percentile", scale=alt.Scale(domain=[0, 100]), title="Percentile among training samples"),
             tooltip=["Measurement", alt.Tooltip("Percentile", format=".0f")]), 130)
        st.caption("These are model inputs in context. They describe the region; they do not prove what drives the forecast.")
    if keys and st.toggle("Show which areas the CNN relies on"):
        o = np.clip(run_occlusion(sample), 0, None); o = o / o.max() if o.max() > 0 else o
        heat = np.asarray(Image.fromarray((o * 255).astype(np.uint8)).resize((256, 256), Image.BICUBIC)) / 255
        img = np.repeat(sample[keys[0]][..., None], 3, 2) / 255
        a = heat[..., None] * 0.65
        st.image(img * (1 - a) + np.array([231, 102, 36]) / 255 * a, width=400, caption="Orange: hiding this area lowers the CNN forecast")
        st.caption("This shows model sensitivity for the CNN only. It does not show what physically causes a flare.")


st.title("SOLARSIGHT AI")
st.caption("Solar activity forecasting and analysis · research prototype, not an operational forecast · historical data only")
if not (RESULTS / "metrics.json").exists():
    st.error("No results found. Run the training and evaluation scripts listed in the README first."); st.stop()
R, T = results()
F, B = R["final"], R["baseline"]
f, b = R["test"][F], R["test"][B]
tabs = st.tabs(["Overview", "Forecasting", "Model performance", "Scientific analysis", "About"])

with tabs[0]:
    a, z = st.columns([3, 2], gap="large")
    with a:
        st.subheader("Can machine learning improve 24-hour solar flare forecasts?")
        st.write("Solar flares are bursts of radiation that can disrupt radio communication. Their strength spans a million-fold range, and forecasting them "
                 "is an open problem. SolarSight reads images of a sunspot region from NASA's Solar Dynamics Observatory and estimates the strongest flare in the following 24 hours.")
        st.markdown(f"""
- **Data:** SDOBenchmark, {R['n_train']:,} training and {R['n_test']} test samples from separate active regions
- **Inputs:** 10 image types from 10 minutes before the forecast window, plus 2 from 12 hours before
- **Model:** gradient-boosted trees on physics-based image features, averaged with a small CNN
- **Output:** peak X-ray flux, an uncertainty range and an M/X-class risk flag""")
        st.markdown("**Flare classes.** Each letter is ten times stronger than the one before: B, C, M, X. M and X flares are the ones that matter most for radio blackouts.")
    with z:
        ids = list(json.loads((EXAMPLES / "index.json").read_text()))
        st.image(example(ids[0])["131@T-10min"], width="stretch", caption=f"Active region {ids[0].split('_')[0]} at 131 Å, 10 minutes before the forecast window that contained the test set's largest flare")
    c = st.columns(3)
    c[0].metric("Typical error (log scale)", f"{f['log_mae']:.2f} decades", f"baseline {b['log_mae']:.2f}", delta_color="off", delta_arrow="off")
    c[1].metric("Official MAE", f"{f['mae']:.2e} W/m²", f"baseline {b['mae']:.2e}", delta_color="off", delta_arrow="off")
    c[2].metric("M-class skill (TSS)", f"{R['m_class']['watch']['tss']:.2f}", "0 = no skill, 1 = perfect", delta_color="off", delta_arrow="off")

with tabs[1]:
    mode = st.radio("Input", ["Test-set example", "Upload observations"], horizontal=True)
    if mode == "Test-set example":
        idx = json.loads((EXAMPLES / "index.json").read_text())
        i = st.selectbox("Historical case", list(idx), format_func=lambda k: f"{idx[k]} · region {k.split('_')[0]} · {T.set_index('id').loc[k, 'end']:%d %b %Y %H:%M} UTC")
        st.caption("The forecast is computed live by the saved models. The outcome is known because this is historical data the models never trained on. Best and worst cases are both included.")
        show_forecast(example(i), T.set_index("id").loc[i, "peak_flux"])
    else:
        st.write("Upload 256×256 SDOBenchmark images of one active region, keeping their original file names. Missing channels are allowed.")
        up = st.file_uploader("Images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if up:
            try:
                sample, used, last = parse_uploads(up)
                st.caption(f"Using {used} of {len(up)} files. Forecast window starts about 10 minutes after {last:%d %b %Y %H:%M} UTC.")
                show_forecast(sample)
            except Exception as e:
                st.error(f"Could not read these files: {e}")

with tabs[2]:
    v = R["log_mae_vs_baseline"]; w = R["mae_vs_baseline"]
    st.subheader("Model against baseline")
    st.dataframe(pd.DataFrame([{"Model": n, "MAE (W/m²)": f"{m['mae']:.3e}", "MAE 95% CI": f"{m['mae_ci'][0]:.1e} – {m['mae_ci'][1]:.1e}", "Log error (decades)": round(m["log_mae"], 3),
                                "Log error 95% CI": f"{m['log_mae_ci'][0]:.2f} – {m['log_mae_ci'][1]:.2f}", "Within 10×": f"{m['within_10x']:.0%}", "Rank correlation": round(m["rank_corr"], 2)}
                               for n, m in R["test"].items()]), hide_index=True, width="stretch")
    st.markdown(f"**Log error:** the model changes the baseline by {v['diff']:+.2f} decades (95% CI {v['ci'][0]:+.2f} to {v['ci'][1]:+.2f}). "
                f"**Official MAE:** {w['diff']:+.2e} W/m² (95% CI {w['ci'][0]:+.1e} to {w['ci'][1]:+.1e}). Negative is better.")
    st.info(f"Why two metrics? Just 3% of test samples produce {R['share_of_baseline_mae_from_top_3pct']:.0%} of the baseline's official MAE, so that number mostly measures a few extreme flares. Log error weighs every sample equally.")
    l, r = st.columns(2)
    with l:
        st.markdown("**Actual and predicted peak flux**")
        ax = dict(scale=alt.Scale(type="log", domain=[1e-9, 2e-3]), axis=alt.Axis(format=".0e", values=[1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3]))
        tip = ["id", "class", alt.Tooltip("peak_flux", format=".1e", title="actual"), alt.Tooltip("predicted", format=".1e")]
        dots = alt.Chart(T).mark_circle(size=64, color=BLUE, opacity=.55).encode(x=alt.X("peak_flux", title="Actual (W/m²)", **ax), y=alt.Y("predicted", title="Predicted (W/m²)", **ax), tooltip=tip)
        line = alt.Chart(pd.DataFrame({"v": [1e-9, 2e-3]})).mark_line(color=GREY, strokeDash=[4, 4]).encode(x=alt.X("v", **ax), y=alt.Y("v", **ax))
        show(line + dots, 380); st.caption("Dashed line: perfect forecast. The column at 1e-9 holds quiet samples, which carry a placeholder label.")
    with r:
        st.markdown("**Error distribution**")
        e = pd.concat([pd.DataFrame({"error": np.log10(T[c] / T["peak_flux"]), "Model": n}) for c, n in (("predicted", F), ("baseline", B))])
        for n, colour in ((F, BLUE), (B, GREY)):
            st.caption(n)
            show(alt.Chart(e[e["Model"] == n]).mark_bar(color=colour, cornerRadiusEnd=3).encode(x=alt.X("error", bin=alt.Bin(step=.5, extent=[-6, 5]), title="Decades too low (−) or too high (+)"),
                 y=alt.Y("count()", title="Samples"), tooltip=[alt.Tooltip("error", bin=alt.Bin(step=.5, extent=[-6, 5])), "count()"]), 170)
    m = R["m_class"]; st.subheader("Detecting M-class and X-class flares")
    st.dataframe(pd.DataFrame([{"Alert level": n, "Flares caught": f"{s['hits']} of {s['hits'] + s['misses']} ({s['recall']:.0%})", "False alarms": f"{s['false_alarms']} of {s['false_alarms'] + s['correct_quiet']}",
                                "Alerts that were right": f"{s['precision']:.0%}", "TSS": f"{s['tss']:.2f} ({s['tss_ci'][0]:.2f} – {s['tss_ci'][1]:.2f})"} for n, s in (("Elevated (sensitive)", m["watch"]), ("High (strict)", m["warning"]))]), hide_index=True, width="stretch")
    st.caption("Both thresholds were chosen on training data only. TSS is the hit rate minus the false-alarm rate, shown with its 95% interval.")
    l, r = st.columns(2)
    with l:
        st.markdown("**Precision and recall**")
        pr = pd.DataFrame(R["pr_curve"], columns=["Recall", "Precision"]); pct = alt.Axis(format="%")
        pts = pd.DataFrame([{"Recall": m[k]["recall"], "Precision": m[k]["precision"], "Level": n} for k, n in (("watch", "Elevated"), ("warning", "High"))])
        one = alt.Scale(domain=[0, 1])
        show(alt.Chart(pr).mark_line(color=BLUE, strokeWidth=2).encode(x=alt.X("Recall", axis=pct, scale=one, title="Share of M/X flares caught"), y=alt.Y("Precision", axis=pct, scale=one, title="Share of alerts that were right"), order="Recall")
             + alt.Chart(pts).mark_point(color=ORANGE, filled=True, size=110, opacity=1).encode(x="Recall", y="Precision", tooltip=["Level", alt.Tooltip("Recall", format=".0%"), alt.Tooltip("Precision", format=".0%")])
             + alt.Chart(pts).mark_text(color="#efefef", dy=-14).encode(x="Recall", y="Precision", text="Level")
             + alt.Chart(pd.DataFrame({"v": [m["base_rate"]]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="v"), 300)
        st.caption(f"Dashed line: alerting at random ({m['base_rate']:.0%} of test samples had an M or X flare).")
    with r:
        st.markdown("**Can the alert score be read as a probability?**")
        st.dataframe(pd.DataFrame([{"Test samples": v["n"], "Average model score": f"{v['predicted']:.0%}", "Had an M/X flare": f"{v['observed']:.0%}"} for v in R["reliability"]]), hide_index=True, width="stretch")
        st.caption("Not directly. The test period was about three times more active than training, so compare the two columns before reading a score as a chance.")

with tabs[3]:
    st.subheader("Where the model works and where it fails")
    k = pd.DataFrame([{"class": c, "Model": n, "error": s[key], "n": s["n"]} for c, s in R["by_class"].items() for n, key in ((F, "log_mae"), (B, "baseline_log_mae"))])
    show(alt.Chart(k).mark_bar(cornerRadiusEnd=4).encode(x=alt.X("class", sort=ORDER, title="Actual flare class", axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Model", sort=[F, B], scale=alt.Scale(paddingInner=.06)),
         y=alt.Y("error", title="Mean log error (decades)"), color=alt.Color("Model", sort=[F, B], scale=alt.Scale(domain=[F, B], range=[BLUE, GREY])), tooltip=["class", "Model", alt.Tooltip("error", format=".2f"), "n"]), 300)
    st.caption("The baseline always predicts a B5 flare, so it is nearly right on B-class samples by construction and far off everywhere else.")
    l, r = st.columns(2, gap="large")
    with l:
        st.markdown("**Which observations matter**")
        q = pd.DataFrame(R["importance"].items(), columns=["input", "loss"])
        show(alt.Chart(q).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(y=alt.Y("input", sort="-x", title=None), x=alt.X("loss", title="Added log error when shuffled (decades)"), tooltip=["input", alt.Tooltip("loss", format=".3f")]), 340)
        st.caption("Trees only. Related channels can stand in for each other, so a low bar does not mean a channel is useless.")
    with r:
        st.markdown("**Missing observations**")
        st.dataframe(pd.DataFrame([{"Test samples": n, "Count": s["n"], "Model log error": round(s["log_mae"], 2), "Baseline log error": round(s["baseline_log_mae"], 2)} for n, s in R["by_completeness"].items()]), hide_index=True, width="stretch")
        st.markdown("**Uncertainty range**")
        st.write(f"The range is built to contain 80% of outcomes. On the test set it contains {R['interval']['test_coverage']:.0%}, with a median width of {R['interval']['median_width_decades']:.1f} decades.")
        st.markdown("**Largest errors**")
        w = T.assign(e=T["log_error"].abs()).nlargest(8, "e")
        st.dataframe(pd.DataFrame({"Region": w["region"], "Window start": w["end"].dt.strftime("%Y-%m-%d %H:%M"), "Actual": w["peak_flux"].map(goes_class), "Predicted": w["predicted"].map(goes_class)}), hide_index=True, width="stretch")
    st.markdown("**Is it just reading the calendar?**")
    fo, yr = R["flaring_only"], [v["rank_corr"] for v in R["by_year"].values()]
    st.write(f"The instrument dims with age, so a model could cheat by inferring the date. Date alone has a rank correlation of only {R['rank_corr_of_date_alone']:.2f} with flare strength, "
             f"while the model scores {min(yr):.2f} to {max(yr):.2f} within each single year.")
    st.subheader("Limitations")
    x = R["by_class"]["X"]
    st.markdown(f"""
- **It underestimates the strongest flares.** X-class forecasts are too low by {-x['bias']:.1f} decades on average, across {x['n']} samples.
- **It is better at ranking than at exact strength.** Among samples that did flare, a constant guess at the training mean has a lower log error ({fo['constant_mean_log_mae']:.2f}) than the model ({fo['log_mae']:.2f}). The model's gain comes from separating quiet from active regions and ranking them.
- **Risk flags are often false.** {R['m_class']['watch']['precision']:.0%} of Elevated flags and {R['m_class']['warning']['precision']:.0%} of High flags had an M or X flare.
- **The uncertainty range is weakest when it matters most.** It contains {R['interval']['coverage_when_M_or_X']:.0%} of the samples with an M or X flare, against {R['interval']['test_coverage']:.0%} overall.""")
    st.markdown("""
- **Quiet labels are placeholders.** Samples with no recorded flare are labelled 1e-9 by the dataset authors. That is not a measured flux, and it inflates log errors for quiet samples.
- **Training and test sets differ.** M and X flares are 6% of training samples but 20% of test samples, so results may not transfer to other periods.
- **Few extreme examples.** X flares come from only 16 training regions and 5 test regions.
- **Samples are not independent.** Several come from the same active region, so confidence intervals resample whole regions.
- **Images are simplified.** They are 8-bit JPEGs with magnetic field clipped at ±250 gauss. Strong sunspot fields saturate, and features are proxies rather than calibrated physical measurements.
- **The instrument ages.** SDO's ultraviolet channels dim over the years, which can confuse a model that relies on brightness.
- **One solar cycle.** The data covers 2012 to 2017 only.""")

with tabs[4]:
    st.markdown(f"""
### Methodology
1. Images are aligned to the metadata observation window. Folder dates are not reliable in this release.
2. Each image becomes a few physical measurements, such as brightness, structure and the strength of field where opposite magnetic polarities touch.
3. Trees and a CNN are trained to minimise absolute error on log flux. This targets the median, which is also what minimises the official MAE.
4. Models are compared by 5-fold cross-validation that keeps each active region in one fold. The official test split never chooses a model or setting. It was scored twice: once for version 1 and once for this version.

### Dataset
[SDOBenchmark](https://i4ds.github.io/SDOBenchmark/) by Roman Bolzern and Michael Aerni, Institute for Data Science, FHNW, Switzerland. Released as CC0 on Kaggle. Images courtesy of NASA/SDO and the AIA and HMI science teams.

### References
- Lemen et al. (2012), *The Atmospheric Imaging Assembly on SDO*, Solar Physics 275
- Scherrer et al. (2012), *The Helioseismic and Magnetic Imager on SDO*, Solar Physics 275
- Schrijver (2007), *A characteristic magnetic field pattern associated with all major solar flares*, ApJ 655
- Bobra & Couvidat (2015), *Solar flare prediction using SDO/HMI vector magnetic field data*, ApJ 798

### AI-tool disclosure
The code, dashboard and documentation were developed with substantial help from Claude Code (Anthropic). All reported numbers come from running the code in this repository.""")
