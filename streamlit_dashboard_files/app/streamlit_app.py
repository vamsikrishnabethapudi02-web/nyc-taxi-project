"""
NYC Yellow Taxi · High-fare prediction dashboard (Streamlit)
DATA-230 · Group 9 · Final presentation, interactive dashboard (Streamlit)

Run from the repository root:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Reads the files that train_model.py writes to app/model_outputs/ (final XGBoost run, Dec 1 2026).
"""
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
OUT = APP_DIR / "model_outputs"
if str(APP_DIR) not in sys.path:          # model.joblib pickles taxi_model_utils.HighFareModel
    sys.path.insert(0, str(APP_DIR))

REPO_URL = "https://github.com/vamsikrishnabethapudi02-web/nyc-taxi-project"

# ---------------------------------------------------------------------------------------------- tokens
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, INK2, GRID, AXIS, MUTED, NAVY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b8bec7", "#0e3d7e"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
SEQ = [[0.0, "#eef5fe"], [0.15, "#cce3fd"], [0.35, "#84b9f3"], [0.55, "#338ced"],
       [0.75, "#1b64be"], [1.0, "#0e3d7e"]]                       # one hue, light -> dark

FINAL = "XGBoost"
NICE = {"Always 'not high-fare'": "Always 'no'", "Pickup-area lookup": "Area lookup",
        "Baseline: airport pickup = high-fare": "Airport rule", "Logistic regression": "Logistic regression",
        "Random forest": "Random forest", "XGBoost": "XGBoost (final)", "XGBoost + RatecodeID": "XGBoost + rate code"}
MODEL_COLOR = {"XGBoost": BLUE, "Random forest": ORANGE, "Logistic regression": AQUA,
               "Baseline: airport pickup = high-fare": YELLOW, "XGBoost + RatecodeID": VIOLET}
OUTCOME_COLOR = {"Caught": AQUA, "False alarm": ORANGE, "Missed": BLUE, "Correct: not high": "#d9dde3"}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
AREA_ORDER = ["JFK Airport", "LaGuardia Airport", "Queens", "Brooklyn", "Bronx",
              "Other (Staten Is., NJ, edges)", "Manhattan: below 14th St",
              "Manhattan: 14th to 59th St", "Manhattan: above 59th St"]
SHORT_AREA = {"JFK Airport": "JFK", "LaGuardia Airport": "LaGuardia", "Queens": "Queens",
              "Brooklyn": "Brooklyn", "Bronx": "Bronx", "Other (Staten Is., NJ, edges)": "Other",
              "Manhattan: below 14th St": "Manh. < 14th", "Manhattan: 14th to 59th St": "Manh. 14th–59th",
              "Manhattan: above 59th St": "Manh. > 59th"}
AREA_GROUPS = {"All areas": None,
               "Manhattan": [a for a in AREA_ORDER if a.startswith("Manhattan")],
               "Airports": ["JFK Airport", "LaGuardia Airport"],
               "Outer boroughs": ["Queens", "Brooklyn", "Bronx", "Other (Staten Is., NJ, edges)"]}
LANDMARKS = {   # every point checked against assign_area()
    "Times Square": (40.7580, -73.9855), "Grand Central Terminal": (40.7527, -73.9772),
    "Penn Station": (40.7506, -73.9935), "Chelsea Market": (40.7424, -74.0061),
    "Union Square": (40.7359, -73.9911), "SoHo": (40.7233, -74.0030), "Wall Street": (40.7069, -74.0113),
    "Columbus Circle": (40.7681, -73.9819), "Upper East Side (The Met)": (40.7794, -73.9632),
    "Upper West Side (AMNH)": (40.7813, -73.9740), "Harlem (Apollo Theater)": (40.8100, -73.9500),
    "JFK Airport (Terminal 4)": (40.6441, -73.7823), "LaGuardia Airport (Terminal B)": (40.7740, -73.8720),
    "Williamsburg, Brooklyn": (40.7081, -73.9571), "Downtown Brooklyn": (40.6826, -73.9754),
    "Long Island City, Queens": (40.7447, -73.9485), "Astoria, Queens": (40.7644, -73.9235),
    "Yankee Stadium, Bronx": (40.8296, -73.9262)}

st.set_page_config(page_title="NYC Taxi · High-fare dashboard", page_icon="🚕", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------------------------------------- compat
_ST_VER = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
_NEW_WIDTH_API = _ST_VER >= (1, 50)
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
               "toImageButtonOptions": {"format": "png", "scale": 2}}


def show(fig, key):
    if _NEW_WIDTH_API:
        st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOT_CONFIG, key=key)


def table(df, **kw):
    if _NEW_WIDTH_API:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def seg(label, options, default, key, label_visibility="visible"):
    if hasattr(st, "segmented_control"):
        v = st.segmented_control(label, options, default=default, key=key, label_visibility=label_visibility)
        return default if v is None else v
    return st.radio(label, options, index=options.index(default), horizontal=True, key=key,
                    label_visibility=label_visibility)


# ---------------------------------------------------------------------------------------------- style
st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem; padding-bottom: 1.5rem; max-width: 1600px;}}
header[data-testid="stHeader"] {{background: transparent;}}
div[class*="st-key-card_"], div[data-testid="stVerticalBlockBorderWrapper"] {{background: #fff; border-radius: 12px;}}
.topbar {{display:flex; align-items:center; justify-content:space-between; background:{NAVY}; color:#fff;
          border-radius:12px; padding:.75rem 1.2rem; margin-bottom:.8rem;}}
.topbar .t {{font-size:1.3rem; font-weight:700; letter-spacing:-.01em;}}
.topbar .s {{font-size:.85rem; color:rgba(255,255,255,.8); margin-top:.1rem;}}
.topbar .b {{font-size:.78rem; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25);
             border-radius:999px; padding:.2rem .7rem; white-space:nowrap;}}
.kpi {{background:#fff; border:1px solid rgba(11,11,11,.08); border-radius:12px; padding:.7rem .95rem;}}
.kpi .l {{color:{INK2}; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; font-weight:650;}}
.kpi .v {{color:{INK}; font-size:1.7rem; font-weight:700; line-height:1.15; margin-top:.1rem;}}
.kpi .d {{color:{INK2}; font-size:.78rem;}}
.kpi.a {{border-top:3px solid {BLUE};}}
.ct {{font-size:.95rem; font-weight:650; color:{INK}; margin:0 0 .1rem 0;}}
.meter {{position:relative; height:12px; background:#eef1f5; border-radius:999px; margin:.5rem 0 .25rem 0;}}
.meter .f {{position:absolute; left:0; top:0; bottom:0; border-radius:999px;}}
.meter .m {{position:absolute; top:-4px; bottom:-4px; width:2px; background:{INK};}}
.pill {{display:inline-block; border-radius:999px; padding:.18rem .7rem; font-weight:700; font-size:.85rem; color:#fff;}}
.foot {{color:{INK2}; font-size:.78rem; margin-top:.4rem;}}
button[data-baseweb="tab"] p {{font-size:.98rem; font-weight:650;}}
</style>
""", unsafe_allow_html=True)


def title(text):
    st.markdown(f"<p class='ct'>{text}</p>", unsafe_allow_html=True)


def kpi(col, label, value, sub="", accent=False):
    col.markdown(f"<div class='kpi{' a' if accent else ''}'><div class='l'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='d'>{sub}</div></div>", unsafe_allow_html=True)


def _half_up(x, d):
    """Round half up on the stored decimal value (0.3495 -> 0.350), the way the report rounds."""
    return Decimal(str(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)


def f3(x, d=3):
    return f"{_half_up(float(x), d)}"


def pct(x, d=1):
    return f"{_half_up(float(x) * 100, d)}%"


def base(fig, h=300, legend=True):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=6, r=14, t=6, b=6),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=12, color=INK), showlegend=legend,
                      hoverlabel=dict(bgcolor="white", bordercolor=AXIS, font=dict(family=FONT, size=12, color=INK)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0,
                                  font=dict(color=INK2, size=11), title=dict(text="")))
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK2),
                     title_font=dict(color=INK2, size=11))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK2),
                     title_font=dict(color=INK2, size=11))
    try:
        fig.update_layout(barcornerradius=4)
    except ValueError:      # plotly < 5.19
        pass
    return fig


def map_trace(**kw):
    return go.Scattermap(**kw) if hasattr(go, "Scattermap") else go.Scattermapbox(**kw)


def map_layout(fig, lat, lon, zoom, h):
    key = "map" if hasattr(go, "Scattermap") else "mapbox"
    fig.update_layout(**{key: dict(style="carto-positron", center=dict(lat=lat, lon=lon), zoom=zoom)},
                      height=h, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=11, color=INK),
                      legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
                                  bgcolor="rgba(255,255,255,0.85)", font=dict(color=INK, size=11)))
    return fig


# ---------------------------------------------------------------------------------------------- data
def _read_json(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner="Loading model results…")   # shared, never mutated
def load_data():
    d = {"meta": _read_json("metadata.json"), "run": _read_json("run_summary.json")}
    for name in ["metrics", "curves", "performance_by_area", "area_hour_summary", "calibration"]:
        p = OUT / f"{name}.csv"
        d[name] = pd.read_csv(p) if p.exists() else None
    keep = ["pickup_hour", "pickup_dow", "is_weekend", "pickup_area", "pickup_latitude", "pickup_longitude",
            "fare_amount", "high_fare"]
    preds = pd.read_csv(OUT / "predictions_test.csv")
    preds = preds[keep + [c for c in preds.columns if c.startswith("prob__")]].copy()
    preds["pickup_area"] = preds["pickup_area"].astype(str)
    d["preds"] = preds
    return d


@st.cache_resource(show_spinner="Loading the XGBoost model…")
def load_model():
    import joblib
    return joblib.load(OUT / "model.joblib")


def confusion(y, p, thr):
    flag = p >= thr
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, flagged=(tp + fp) / max(len(y), 1))


def average_precision(y, p):
    """Same definition as sklearn.metrics.average_precision_score."""
    y = np.asarray(y); p = np.asarray(p)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    p_s, y_s = p[order], y[order]
    last = np.r_[np.where(np.diff(p_s))[0], len(p_s) - 1]
    tp = np.cumsum(y_s)[last]; fp = (last + 1) - tp
    return float(np.sum(np.diff(np.r_[0.0, tp / n_pos]) * (tp / (tp + fp))))


def sweep(y, p, grid):
    y = np.asarray(y); p = np.asarray(p)
    all_sorted = np.sort(p); pos_sorted = np.sort(p[y == 1])
    n_flag = len(p) - np.searchsorted(all_sorted, grid, side="left")
    tp = len(pos_sorted) - np.searchsorted(pos_sorted, grid, side="left")
    prec = np.divide(tp, n_flag, out=np.zeros(len(grid)), where=n_flag > 0)
    rec = tp / max(len(pos_sorted), 1)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(grid)), where=(prec + rec) > 0)
    return pd.DataFrame({"threshold": grid, "precision": prec, "recall": rec, "f1": f1})


if not (OUT / "predictions_test.csv").exists():
    st.error("No model results in app/model_outputs/. Run train_model.py first (see README_ML.md).")
    st.stop()

D = load_data()
meta, run, metrics, preds = D["meta"], D["run"], D["metrics"], D["preds"]
MM = run.get("model_metrics", {})
CUT = float(meta.get("high_fare_cutoff", 16.0))
N_TEST = int(meta.get("test_rows", run.get("rows_test", 0)))
POS_TEST = float(MM.get(FINAL, {}).get("positive_share", preds["high_fare"].mean()))
THRESH = meta.get("thresholds", {})
PROB_MODELS = [c[len("prob__"):] for c in preds.columns if c.startswith("prob__")]
MODEL_CHOICES = [m for m in ["XGBoost", "Random forest", "Logistic regression",
                             "Baseline: airport pickup = high-fare", "XGBoost + RatecodeID"] if m in PROB_MODELS]
area_perf, ahs = D["performance_by_area"], D["area_hour_summary"]


def full_metric(model, key, subset="All trips"):
    if subset == "All trips" and model in MM:
        return MM[model].get(key)
    r = metrics[(metrics["model"] == model) & (metrics["subset"] == subset)]
    return float(r.iloc[0][key]) if len(r) and key in r else None


def model_row(model_, subset="All trips"):
    """Exact full-test-month results for one model at its validation-tuned threshold (metrics.csv)."""
    r = metrics[(metrics["model"] == model_) & (metrics["subset"] == subset)]
    return r.iloc[0] if len(r) else None


def tuned(model_):
    return float(THRESH.get(model_, 0.5))


def group_metrics(d, keys, col, t):
    g = d[keys + ["high_fare", col]].copy()
    g["f"] = (g[col] >= t).astype(int)
    g["tp"] = g["f"] * g["high_fare"]; g["fp"] = g["f"] * (1 - g["high_fare"]); g["fn"] = (1 - g["f"]) * g["high_fare"]
    a = g.groupby(keys).agg(trips=("high_fare", "size"), actual_rate=("high_fare", "mean"),
                            predicted_rate=(col, "mean"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum")).reset_index()
    a["precision"] = np.where(a["tp"] + a["fp"] > 0, a["tp"] / (a["tp"] + a["fp"]).clip(lower=1), 0.0)
    a["recall"] = np.where(a["tp"] + a["fn"] > 0, a["tp"] / (a["tp"] + a["fn"]).clip(lower=1), 0.0)
    a["f1"] = np.where(a["precision"] + a["recall"] > 0,
                       2 * a["precision"] * a["recall"] / (a["precision"] + a["recall"]).clip(lower=1e-12), 0.0)
    return a


@st.cache_data(show_spinner=False)
def area_table(model_):
    """Per-area results: XGBoost from the full-test file, other models from the 150k sample (same tuned threshold)."""
    if model_ == FINAL and area_perf is not None:
        return area_perf, "full test month"
    return group_metrics(preds, ["pickup_area"], f"prob__{model_}", tuned(model_)), "150k-trip sample"


@st.cache_data(show_spinner=False)
def area_hour_table(model_):
    if model_ == FINAL and ahs is not None:
        return ahs, "full test month"
    return group_metrics(preds, ["pickup_area", "pickup_hour"], f"prob__{model_}", tuned(model_)), "150k-trip sample"


@st.cache_data(show_spinner=False)
def calib_table(model_):
    if model_ == FINAL and D["calibration"] is not None:
        return D["calibration"], "full test month"
    pr = preds[f"prob__{model_}"]
    edges = np.unique(np.quantile(pr, np.linspace(0, 1, 21)))
    b = np.clip(np.searchsorted(edges, pr, side="right") - 1, 0, max(len(edges) - 2, 0))
    c = preds.assign(b=b).groupby("b").agg(mean_predicted=(f"prob__{model_}", "mean"),
                                           observed_rate=("high_fare", "mean"), n=("high_fare", "size")).reset_index()
    return c, "150k-trip sample"


# ---------------------------------------------------------------------------------------------- header + filter bar
st.markdown(f"""<div class="topbar"><div><div class="t">🚕 NYC Taxi · High-Fare Prediction Dashboard</div>
<div class="s">5 models · pickup-time inputs only · tested on March 2016 ({N_TEST:,} trips) · high fare = fare &gt; &#36;{CUT:.0f}</div></div>
<div class="b">DATA-230 · Group 9</div></div>""", unsafe_allow_html=True)

with st.container(border=True, key="card_1"):
    f = st.columns([1.5, 1.7, 1.3, 1.7, 1.6])
    model = f[0].selectbox("Model", MODEL_CHOICES, index=0, format_func=lambda m: NICE.get(m, m))
    default_thr = float(THRESH.get(model, 0.5))          # exact validation-tuned threshold, e.g. 0.2316
    thr_opts = sorted(set([round(x, 2) for x in np.arange(0.02, 0.981, 0.01)] + [default_thr]))
    thr = f[1].select_slider("Decision threshold", options=thr_opts, value=default_thr, key=f"thr_{model}",
                             format_func=lambda v: f"{v:.4f} (tuned)" if v == default_thr else f"{v:.2f}",
                             help=f"Trips at or above this probability are flagged. Default {default_thr:.4f} = "
                                  "the model's best-F1 threshold on the validation set.")
    with f[2]:
        day_type = seg("Days", ["All", "Weekdays", "Weekends"], "All", key="day_type")
    hours = f[3].slider("Pickup hours", 0, 23, (0, 23), key="hours")
    area_opts = list(AREA_GROUPS) + [a for a in AREA_ORDER if a in set(preds["pickup_area"])]
    area_sel = f[4].selectbox("Pickup area", area_opts, index=0, key="area_sel")

sel_areas = AREA_GROUPS.get(area_sel, [area_sel]) if area_sel in AREA_GROUPS else [area_sel]
pf = preds
if day_type != "All":
    pf = pf[pf["is_weekend"] == (1 if day_type == "Weekends" else 0)]
pf = pf[pf["pickup_hour"].between(hours[0], hours[1])]
if sel_areas:
    pf = pf[pf["pickup_area"].isin(sel_areas)]
pcol = f"prob__{model}"
y_f, p_f = pf["high_fare"].to_numpy(), pf[pcol].to_numpy()
live = confusion(y_f, p_f, thr) if len(pf) else None
# No filters + the model's own tuned threshold -> show the exact full-test-month results instead of the sample
EXACT = (day_type == "All" and hours == (0, 23) and area_sel == "All areas" and thr == default_thr
         and model_row(model) is not None)
if EXACT:
    _r = model_row(model)
    live = dict(tp=int(_r["tp"]), fp=int(_r["fp"]), fn=int(_r["fn"]), tn=int(_r["tn"]), precision=float(_r["precision"]),
                recall=float(_r["recall"]), f1=float(_r["f1"]), flagged=float((_r["tp"] + _r["fp"]) / _r["n"]),
                pr_auc=float(_r["pr_auc"]), pos=float(_r["positive_rate"]), n=int(_r["n"]))

tabs = st.tabs(["📊 Overview", "🎯 Model performance", "🗺️ Where & when", "🧮 Trip predictor"])

# ================================================================================================ OVERVIEW
with tabs[0]:
    mr = model_row(model)
    best_rule = max(MM.get("Pickup-area lookup", {}).get("f1", 0), MM.get("Baseline: airport pickup = high-fare", {}).get("f1", 0))
    is_rule = model.startswith("Baseline")
    c = st.columns(6)
    kpi(c[0], f"F1 · {NICE.get(model, model)}", f3(mr["f1"]),
        "simple baseline" if is_rule else f"{'+' if mr['f1'] >= best_rule else ''}{f3(mr['f1'] - best_rule)} vs best simple rule", accent=True)
    kpi(c[1], "Recall", pct(mr["recall"]), "high-fare trips caught")
    kpi(c[2], "Precision", pct(mr["precision"]), "flags that are right")
    kpi(c[3], "PR-AUC", f3(mr["pr_auc"]), f"{mr['pr_auc'] / POS_TEST:.1f}× chance")
    kpi(c[4], "ROC-AUC", f3(mr["roc_auc"]), f"tuned threshold {mr['threshold']:.2f}")
    kpi(c[5], "Test trips", f"{N_TEST/1e6:.2f}M", f"{pct(POS_TEST)} high-fare")
    st.caption(f"Exact results of **{NICE.get(model, model)}** on all {N_TEST:,} test trips at its validation-tuned "
               f"threshold ({mr['threshold']:.4f}). Change the model in the filter bar to compare.")
    st.write("")

    a, b = st.columns([1.25, 1], gap="small")
    with a:
        with st.container(border=True, key="card_2"):
            h1, h2 = st.columns([1.2, 1])
            with h1:
                title("Model comparison · full test month")
            with h2:
                subset = seg("Trips", ["All trips", "Non-airport trips", "Manhattan only"], "All trips",
                             key="ov_subset", label_visibility="collapsed")
            order = ["Always 'not high-fare'", "Baseline: airport pickup = high-fare", "Pickup-area lookup",
                     "Logistic regression", "Random forest", "XGBoost", "XGBoost + RatecodeID"]
            rows = []
            for m in order:
                for k_, lab in [("f1", "F1"), ("pr_auc", "PR-AUC")]:
                    v = full_metric(m, k_, subset)
                    if v is not None:
                        rows.append((f"<b>{NICE[m]}</b>" if m == model else NICE[m], lab, float(v), m == model))
            cmp_df = pd.DataFrame(rows, columns=["model", "metric", "value", "sel"])
            fig = go.Figure()
            for lab, color in [("F1", BLUE), ("PR-AUC", ORANGE)]:
                s = cmp_df[cmp_df["metric"] == lab]
                fig.add_trace(go.Bar(x=s["value"], y=s["model"], orientation="h", name=lab,
                                     marker=dict(color=color, opacity=[1.0 if x else 0.35 for x in s["sel"]]),
                                     text=[f3(v, 2) for v in s["value"]], textposition="outside", cliponaxis=False,
                                     textfont=dict(color=INK2, size=11),
                                     hovertemplate="%{y}<br>" + lab + " %{x:.3f}<extra></extra>"))
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.05)
            fig.update_xaxes(range=[0, 1.05], tickformat=".1f")
            fig.update_yaxes(autorange="reversed")
            show(base(fig, 330), "ov_cmp")
    with b:
        with st.container(border=True, key="card_3"):
            title(f"Confusion matrix · {NICE.get(model, model)} @ {mr['threshold']:.2f} · full test month")
            if mr is not None:
                z = np.array([[mr["tn"], mr["fp"]], [mr["fn"], mr["tp"]]], dtype=float)
                rowpct = z / z.sum(axis=1, keepdims=True)
                labels = [["Correct: not high", "False alarm"], ["Missed", "Caught"]]
                text = [[f"<b>{labels[i][j]}</b><br>{int(z[i, j]):,}<br>{rowpct[i, j]:.0%}" for j in range(2)]
                        for i in range(2)]
                fig = go.Figure(go.Heatmap(z=rowpct, x=["Predicted: no", "Predicted: high-fare"],
                                           y=["Actual: no", "Actual: high-fare"], text=text, texttemplate="%{text}",
                                           colorscale=SEQ, zmin=0, zmax=1, showscale=False, xgap=3, ygap=3,
                                           textfont=dict(size=13),
                                           hovertemplate="%{y} · %{x}<br>%{z:.1%} of row<extra></extra>"))
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(side="top", showgrid=False)
                show(base(fig, 330, legend=False), "ov_cm")

    a, b = st.columns([1, 1.25], gap="small")
    with a:
        with st.container(border=True, key="card_4"):
            at, at_src = area_table(model)
            title(f"F1 by pickup area · {NICE.get(model, model)} · {at_src}")
            if at is not None:
                apf = at.assign(o=at["pickup_area"].map({x: i for i, x in enumerate(AREA_ORDER)})).sort_values("o")
                fig = go.Figure(go.Bar(
                    y=[SHORT_AREA.get(x, x) for x in apf["pickup_area"]], x=apf["f1"], orientation="h",
                    marker=dict(color=[BLUE if v >= 0.4 else MUTED for v in apf["f1"]]),
                    text=[f"{v:.2f} · {t:,} trips" for v, t in zip(apf["f1"], apf["trips"])],
                    textposition="outside", cliponaxis=False, textfont=dict(color=INK2, size=11),
                    customdata=apf["trips"], hovertemplate="%{y}<br>F1 %{x:.3f}<br>%{customdata:,} trips<extra></extra>"))
                fig.update_xaxes(range=[0, 1.45], tickvals=[0, 0.5, 1.0])
                fig.update_yaxes(autorange="reversed")
                show(base(fig, 310, legend=False), "ov_area")
    with b:
        with st.container(border=True, key="card_5"):
            title(f"Actual vs predicted share by hour · {NICE.get(model, model)} · {area_sel.lower()}")
            if len(pf):
                hr = pf.groupby("pickup_hour").agg(actual=("high_fare", "mean"), predicted=(pcol, "mean"),
                                                   trips=("high_fare", "size")).reset_index()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=hr["pickup_hour"], y=hr["actual"], name="Actual", mode="lines+markers",
                                         line=dict(color=BLUE, width=2.5), marker=dict(size=7), customdata=hr["trips"],
                                         hovertemplate="%{x}:00 · actual %{y:.1%}<br>%{customdata:,} trips<extra></extra>"))
                fig.add_trace(go.Scatter(x=hr["pickup_hour"], y=hr["predicted"], name="Predicted", mode="lines+markers",
                                         line=dict(color=ORANGE, width=2.5), marker=dict(size=7),
                                         hovertemplate="%{x}:00 · predicted %{y:.1%}<extra></extra>"))
                fig.update_xaxes(title="Pickup hour", dtick=3, range=[-0.5, 23.5])
                fig.update_yaxes(tickformat=".0%", rangemode="tozero")
                show(base(fig, 310), "ov_hour")
            else:
                st.info("No trips match the filters.")

# ================================================================================================ PERFORMANCE
with tabs[1]:
    if live is None:
        st.warning("No trips match the filters.")
    else:
        ap_live = live["pr_auc"] if EXACT else average_precision(y_f, p_f)
        pos_live = live["pos"] if EXACT else y_f.mean()
        src_live = f"full test month ({live['n']:,} trips)" if EXACT else f"{len(pf):,} sampled trips"
        c = st.columns(5)
        kpi(c[0], "Recall", pct(live["recall"]), "high-fare caught", accent=True)
        kpi(c[1], "Precision", pct(live["precision"]), "flags correct")
        kpi(c[2], "F1", f3(live["f1"]), f"threshold {thr:.4f}" if thr == default_thr else f"threshold {thr:.2f}")
        kpi(c[3], "PR-AUC", "–" if np.isnan(ap_live) else f3(ap_live), f"chance {f3(pos_live)}")
        kpi(c[4], "Flagged", pct(live["flagged"]), src_live)
        st.caption(f"**{NICE.get(model, model)}** · " + ("exact full-test results at the tuned threshold. Move the threshold "
                   "or a filter to explore live on the 150k-trip sample." if EXACT else
                   "live on the 150k-trip sample. Reset filters and threshold to see the exact full-test results."))
        st.write("")

        a, b = st.columns(2, gap="small")
        with a:
            with st.container(border=True, key="card_6"):
                h1, h2 = st.columns([1.3, 1])
                with h1:
                    title("Precision–recall / ROC curves · all models")
                with h2:
                    kind = seg("Curve", ["PR", "ROC"], "PR", key="curve_kind", label_visibility="collapsed")
                curves = D["curves"]
                fig = go.Figure()
                for m in [x for x in MODEL_COLOR if x != model] + [model]:
                    cv = curves[(curves["model"] == m) & (curves["curve"] == kind)]
                    if not len(cv):
                        continue
                    sel = m == model
                    fig.add_trace(go.Scatter(
                        x=cv["x"], y=cv["y"], mode="lines+markers" if len(cv) <= 3 else "lines", name=NICE[m],
                        line=dict(color=MODEL_COLOR[m], width=3 if sel else 1.5,
                                  dash="dash" if m == "XGBoost + RatecodeID" else "solid"),
                        marker=dict(size=7), opacity=1 if sel else 0.7, customdata=cv["threshold"],
                        hovertemplate=NICE[m] + "<br>%{x:.3f}, %{y:.3f} · thr %{customdata:.2f}<extra></extra>"))
                if kind == "PR":
                    fig.add_hline(y=POS_TEST, line=dict(color=INK2, width=1, dash="dot"))
                    # the curves are full-test; the dot is the exact full-test point at the tuned threshold,
                    # otherwise the point at your threshold on all 150k sampled trips
                    _mr = model_row(model)
                    full = ({"recall": float(_mr["recall"]), "precision": float(_mr["precision"])}
                            if thr == default_thr and _mr is not None
                            else confusion(preds["high_fare"].to_numpy(), preds[pcol].to_numpy(), thr))
                    fig.add_trace(go.Scatter(x=[full["recall"]], y=[full["precision"]], mode="markers",
                                             name=f"Threshold {thr:.4f}" if thr == default_thr else f"Threshold {thr:.2f}",
                                             marker=dict(size=13, color=MODEL_COLOR.get(model, BLUE),
                                                         line=dict(color="white", width=2)),
                                             hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>"))
                    fig.update_xaxes(title="Recall", range=[0, 1.01])
                    fig.update_yaxes(title="Precision", range=[0, 1.02])
                else:
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                                             line=dict(color=INK2, width=1, dash="dot"), hoverinfo="skip"))
                    fig.update_xaxes(title="False positive rate", range=[0, 1.01])
                    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
                show(base(fig, 340), "perf_curves")
        with b:
            with st.container(border=True, key="card_7"):
                title("Threshold trade-off · filtered trips")
                sw = sweep(y_f, p_f, np.round(np.arange(0.02, 0.981, 0.01), 2))
                fig = go.Figure()
                for col_, name, color in [("recall", "Recall", BLUE), ("precision", "Precision", ORANGE), ("f1", "F1", AQUA)]:
                    fig.add_trace(go.Scatter(x=sw["threshold"], y=sw[col_], mode="lines", name=name,
                                             line=dict(color=color, width=2.5),
                                             hovertemplate=name + " %{y:.3f}<extra></extra>"))
                fig.add_vline(x=thr, line=dict(color=INK, width=1.5))
                fig.update_xaxes(title="Decision threshold", range=[0, 1])
                fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
                fig.update_layout(hovermode="x unified")
                show(base(fig, 340), "perf_thr")

        a, b, c3 = st.columns(3, gap="small")
        with a:
            with st.container(border=True, key="card_8"):
                title(f"Confusion matrix · {NICE.get(model, model)} · " + ("full test month" if EXACT else f"threshold {thr:.2f}, sample"))
                z = np.array([[live["tn"], live["fp"]], [live["fn"], live["tp"]]], dtype=float)
                rowpct = z / np.clip(z.sum(axis=1, keepdims=True), 1, None)
                labels = [["Correct: not high", "False alarm"], ["Missed", "Caught"]]
                text = [[f"<b>{labels[i][j]}</b><br>{int(z[i, j]):,}<br>{rowpct[i, j]:.0%}" for j in range(2)]
                        for i in range(2)]
                fig = go.Figure(go.Heatmap(z=rowpct, x=["Pred: no", "Pred: high"], y=["Actual: no", "Actual: high"],
                                           text=text, texttemplate="%{text}", colorscale=SEQ, zmin=0, zmax=1,
                                           showscale=False, xgap=3, ygap=3, textfont=dict(size=12),
                                           hovertemplate="%{y} · %{x}<br>%{z:.1%} of row<extra></extra>"))
                fig.update_yaxes(autorange="reversed", showgrid=False)
                fig.update_xaxes(side="top", showgrid=False)
                show(base(fig, 290, legend=False), "perf_cm")
        with b:
            with st.container(border=True, key="card_9"):
                cal, cal_src = calib_table(model)
                title(f"Calibration · {NICE.get(model, model)} · {cal_src}")
                if cal is not None:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                                             line=dict(color=AXIS, width=1.5, dash="dot"), hoverinfo="skip"))
                    fig.add_trace(go.Scatter(x=cal["mean_predicted"], y=cal["observed_rate"], mode="lines+markers",
                                             name=NICE.get(model, model), line=dict(color=BLUE, width=2.5),
                                             marker=dict(size=7, line=dict(color="white", width=1.5)),
                                             customdata=cal["n"],
                                             hovertemplate="predicted %{x:.1%}<br>observed %{y:.1%}<br>%{customdata:,} trips<extra></extra>"))
                    fig.update_xaxes(title="Predicted", range=[0, 1], tickformat=".0%")
                    fig.update_yaxes(title="Observed", range=[0, 1], tickformat=".0%")
                    show(base(fig, 290), "perf_cal")
        with c3:
            with st.container(border=True, key="card_10"):
                title("Rate code ablation · XGBoost F1 · full test")
                abl = pd.DataFrame(run.get("ratecode_ablation", []))
                if len(abl):
                    fig = go.Figure()
                    for fs, color, nm in [("pickup only", BLUE, "Pickup only"), ("pickup + rate code", ORANGE, "+ rate code")]:
                        s = abl[abl["feature_set"] == fs]
                        fig.add_trace(go.Bar(x=["All trips" if x.startswith("all") else "Standard-rate" for x in s["subset"]],
                                             y=s["f1"], name=nm, marker=dict(color=color),
                                             text=[f"{v:.3f}" for v in s["f1"]], textposition="outside", cliponaxis=False,
                                             textfont=dict(color=INK2, size=11),
                                             hovertemplate=nm + " · %{x}<br>F1 %{y:.3f}<extra></extra>"))
                    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.06)
                    fig.update_yaxes(range=[0, 0.6])
                    show(base(fig, 290), "perf_rate")

        with st.expander("Metrics table"):
            mt = metrics[["model", "subset", "threshold", "precision", "recall", "f1", "pr_auc", "roc_auc", "n"]].copy()
            mt["model"] = mt["model"].map(lambda m: NICE.get(m, m))
            table(mt.round(3))

# ================================================================================================ WHERE & WHEN
with tabs[2]:
    if ahs is not None:
        with st.container(border=True, key="card_11"):
            hm_now = st.session_state.get("ww_hm") or "Actual share"   # current selection, so the title can sit left of it
            h1, h2 = st.columns([1.3, 1])
            with h1:
                title("Pickup area × hour · " + ("actual, " if hm_now == "Actual share" else NICE.get(model, model) + ", ")
                      + ("full test month" if hm_now == "Actual share" or model == FINAL else "150k-trip sample"))
            with h2:
                hm_choice = seg("Show", ["Actual share", "Predicted", "F1", "Recall"], "Actual share",
                                key="ww_hm", label_visibility="collapsed")
            v = {"Actual share": "actual_rate", "Predicted": "predicted_rate", "F1": "f1", "Recall": "recall"}[hm_choice]
            hsrc, hsrc_name = (ahs, "full test month") if v == "actual_rate" else area_hour_table(model)
            areas_hm = [x for x in AREA_ORDER if x in set(hsrc["pickup_area"])]
            piv = hsrc.pivot_table(index="pickup_area", columns="pickup_hour", values=v, aggfunc="mean").reindex(areas_hm)
            trips = hsrc.pivot_table(index="pickup_area", columns="pickup_hour", values="trips", aggfunc="sum").reindex(areas_hm)
            hm_cd = np.empty(piv.shape + (2,), dtype=object)
            for i_, a_ in enumerate(areas_hm):
                for j_ in range(piv.shape[1]):
                    t_ = trips.iloc[i_, j_]
                    hm_cd[i_, j_] = [0 if pd.isna(t_) else int(t_), a_]
            zmax = 1.0 if v in ("actual_rate", "predicted_rate") else float(np.nanmax(piv.to_numpy()))
            fig = go.Figure(go.Heatmap(
                z=piv.to_numpy(), x=[f"{h:02d}" for h in piv.columns], y=[SHORT_AREA.get(x, x) for x in areas_hm],
                customdata=hm_cd, colorscale=SEQ, zmin=0, zmax=zmax, xgap=2, ygap=2,
                colorbar=dict(tickformat=".0%" if v != "f1" else ".2f", thickness=10, outlinewidth=0),
                hovertemplate="%{customdata[1]} · %{x}:00<br>" + hm_choice + " %{z:.2f}<br>%{customdata[0]:,} trips<extra></extra>"))
            fig.update_xaxes(title="Pickup hour", showgrid=False)
            fig.update_yaxes(showgrid=False)
            show(base(fig, 320, legend=False), "ww_heat")

    a, b = st.columns([1, 1.35], gap="small")
    with a:
        with st.container(border=True, key="card_12"):
            at, at_src = area_table(model)
            title(f"Actual vs predicted share by area · {NICE.get(model, model)} · {at_src}")
            if at is not None:
                apf = at.assign(o=at["pickup_area"].map({x: i for i, x in enumerate(AREA_ORDER)})).sort_values("o")
                ylab = [SHORT_AREA.get(x, x) for x in apf["pickup_area"]]
                fig = go.Figure()
                fig.add_trace(go.Bar(y=ylab, x=apf["actual_rate"], name="Actual", orientation="h", marker=dict(color=BLUE),
                                     customdata=apf["trips"],
                                     hovertemplate="%{y}<br>actual %{x:.1%}<br>%{customdata:,} trips<extra></extra>"))
                fig.add_trace(go.Bar(y=ylab, x=apf["predicted_rate"], name="Predicted", orientation="h",
                                     marker=dict(color=ORANGE), hovertemplate="%{y}<br>predicted %{x:.1%}<extra></extra>"))
                fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
                fig.update_xaxes(tickformat=".0%", range=[0, 1])
                fig.update_yaxes(autorange="reversed")
                show(base(fig, 440), "ww_area")
    with b:
        with st.container(border=True, key="card_13"):
            h1, h2 = st.columns([1.2, 1])
            with h1:
                title("Pickup map · 6,000 sampled trips")
            with h2:
                color_by = seg("Colour", ["Probability", "Outcome"], "Probability", key="ww_map",
                               label_visibility="collapsed")
            if len(pf):
                pts = pf.sample(n=min(6000, len(pf)), random_state=7).copy()
                cd_cols = ["pickup_area", "pickup_hour", "fare_amount", pcol]
                hover = "%{customdata[0]}<br>%{customdata[1]}:00 · $%{customdata[2]:.2f}<br>P(high) %{customdata[3]:.0%}<extra></extra>"
                fig = go.Figure()
                if color_by == "Probability":
                    pts = pts.sort_values(pcol)
                    fig.add_trace(map_trace(
                        lat=pts["pickup_latitude"], lon=pts["pickup_longitude"], mode="markers",
                        marker=dict(size=6, color=pts[pcol], colorscale=SEQ, cmin=0, cmax=1, opacity=0.8,
                                    colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0, x=0.99)),
                        customdata=pts[cd_cols].to_numpy(), hovertemplate=hover, showlegend=False))
                else:
                    flag = pts[pcol] >= thr
                    hi = pts["high_fare"] == 1
                    pts["outcome"] = np.select([flag & hi, flag & ~hi, ~flag & hi], ["Caught", "False alarm", "Missed"],
                                               "Correct: not high")
                    for oc in ["Correct: not high", "False alarm", "Missed", "Caught"]:
                        s = pts[pts["outcome"] == oc]
                        fig.add_trace(map_trace(
                            lat=s["pickup_latitude"], lon=s["pickup_longitude"], mode="markers", name=oc,
                            marker=dict(size=5 if oc.startswith("Correct") else 7, color=OUTCOME_COLOR[oc],
                                        opacity=0.6 if oc.startswith("Correct") else 0.85),
                            customdata=s[cd_cols].to_numpy(), hovertemplate=oc + "<br>" + hover))
                show(map_layout(fig, 40.745, -73.93, 10.2, 440), "ww_map_chart")
            else:
                st.info("No trips match the filters.")

# ================================================================================================ PREDICTOR
with tabs[3]:
    model_obj, model_err = None, None
    try:
        model_obj = load_model()
    except Exception as e:  # noqa: BLE001
        model_err = str(e)
    from taxi_model_utils import assign_area  # noqa: E402

    with st.container(border=True, key="card_14"):
        c = st.columns([2.2, 1.3, 1.6, 1, 1.3])
        spot = c[0].selectbox("Pickup spot", list(LANDMARKS) + ["Custom coordinates…"], index=0, key="pr_spot")
        day = c[1].selectbox("Day", DAYS, index=4, key="pr_day")
        hour = c[2].slider("Pickup hour", 0, 23, 18, key="pr_hour")
        pax = c[3].selectbox("Passengers", [1, 2, 3, 4, 5, 6], index=0, key="pr_pax")
        vendor = c[4].selectbox("Vendor", ["2", "1"], index=0, key="pr_vendor",
                                format_func=lambda v: {"1": "Creative Mobile (1)", "2": "VeriFone (2)"}[v])
        if spot == "Custom coordinates…":
            cc_ = st.columns(2)
            lat = cc_[0].number_input("Latitude", 40.50, 40.92, 40.7580, 0.001, format="%.4f", key="pr_lat")
            lon = cc_[1].number_input("Longitude", -74.26, -73.70, -73.9855, 0.001, format="%.4f", key="pr_lon")
        else:
            lat, lon = LANDMARKS[spot]
    if model != FINAL:
        st.info(f"Only the final XGBoost model was saved, so the Trip predictor always uses XGBoost "
                f"(you selected {NICE.get(model, model)} for the other tabs).")
    if model_err:
        st.warning(f"Model not loaded (install scikit-learn {meta.get('sklearn_version', '1.6.1')} and xgboost "
                   f"{meta.get('xgboost_version', '3.4.1')}). Showing the model's average by area and hour instead.")

    area = str(assign_area([lat], [lon])[0])
    dow = DAYS.index(day)
    thr_final = float(THRESH.get(FINAL, 0.2316))
    features = meta.get("features", ["pickup_area", "VendorID", "pickup_hour", "pickup_dow", "is_weekend", "year",
                                     "passenger_count", "pickup_latitude", "pickup_longitude"])

    def trip_rows(points, dows, hrs):
        recs = []
        for (la_, lo_) in points:
            ar_ = str(assign_area([la_], [lo_])[0])
            for d_ in dows:
                for h_ in hrs:
                    recs.append(dict(pickup_area=ar_, VendorID=vendor, pickup_hour=h_, pickup_dow=d_,
                                     is_weekend=int(d_ >= 5), year=2016, passenger_count=pax,
                                     pickup_latitude=la_, pickup_longitude=lo_))
        return pd.DataFrame(recs)[features]

    def predict(df):
        if model_obj is not None:
            return model_obj.predict_proba(df)[:, 1]
        lk = ahs.set_index(["pickup_area", "pickup_hour"])["predicted_rate"]
        return np.array([lk.get((a_, h_), np.nan) for a_, h_ in zip(df["pickup_area"], df["pickup_hour"])])

    prob = float(predict(trip_rows([(lat, lon)], [dow], [hour]))[0])
    flagged = prob >= thr_final
    kx = np.cos(np.radians(lat)) * 111.32
    dist = np.sqrt(((preds["pickup_longitude"] - lon) * kx) ** 2 + ((preds["pickup_latitude"] - lat) * 110.57) ** 2)
    hd = (preds["pickup_hour"] - hour).abs()
    near = preds[(dist <= 0.5) & (np.minimum(hd, 24 - hd) <= 1)]

    k = st.columns(4)
    vcol = BLUE if flagged else "#8a929c"
    k[0].markdown(f"<div class='kpi a'><div class='l'>Chance fare &gt; &#36;{CUT:.0f}</div><div class='v'>{prob:.0%}</div>"
                  f"<div class='meter'><div class='f' style='width:{prob*100:.1f}%;background:{vcol}'></div>"
                  f"<div class='m' style='left:{thr_final*100:.1f}%'></div></div>"
                  f"<span class='pill' style='background:{vcol}'>{'HIGH-FARE' if flagged else 'Not flagged'}</span></div>",
                  unsafe_allow_html=True)
    kpi(k[1], "vs average trip", f"{prob / POS_TEST:.1f}×", f"average {POS_TEST:.0%}")
    kpi(k[2], "Pickup zone", SHORT_AREA.get(area, area), f"{day[:3]} {hour:02d}:00 · {pax} pax")
    kpi(k[3], "Real trips nearby", f"{near['high_fare'].mean():.0%}" if len(near) >= 20 else "–",
        f"high-fare · {len(near):,} trips ≤ 500 m, ±1 h")
    st.write("")

    a, b, c3 = st.columns([1.1, 1.6, 1.3], gap="small")
    with a:
        with st.container(border=True, key="card_15"):
            title("Pickup location")
            fig = go.Figure(map_trace(lat=[lat], lon=[lon], mode="markers", marker=dict(size=16, color=BLUE),
                                      hovertemplate=spot + "<br>%{lat:.4f}, %{lon:.4f}<extra></extra>", showlegend=False))
            show(map_layout(fig, lat, lon, 11.0, 380), "pr_map")
    with b:
        with st.container(border=True, key="card_16"):
            title("Same spot, every day × hour")
            z = predict(trip_rows([(lat, lon)], list(range(7)), list(range(24)))).reshape(7, 24)
            fig = go.Figure(go.Heatmap(z=z, x=[f"{h:02d}" for h in range(24)], y=[d_[:3] for d_ in DAYS], colorscale=SEQ,
                                       zmin=0, zmax=max(0.5, float(np.nanmax(z))), xgap=2, ygap=2,
                                       colorbar=dict(tickformat=".0%", thickness=10, outlinewidth=0),
                                       hovertemplate="%{y} %{x}:00<br>P(high) %{z:.0%}<extra></extra>"))
            yy, xx = np.where(z >= thr_final)
            if len(yy):
                fig.add_trace(go.Scatter(x=[f"{h:02d}" for h in xx], y=[DAYS[d_][:3] for d_ in yy], mode="markers",
                                         marker=dict(size=5, color="white", line=dict(color=INK, width=1)),
                                         name="Flagged", hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=[f"{hour:02d}"], y=[day[:3]], mode="markers", name="Your trip",
                                     marker=dict(size=15, symbol="square-open", color=ORANGE, line=dict(width=3)),
                                     hoverinfo="skip", showlegend=False))
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(title="Pickup hour", showgrid=False, dtick=3)
            show(base(fig, 380, legend=False), "pr_grid")
    with c3:
        with st.container(border=True, key="card_17"):
            title(f"Other spots · {day[:3]} {hour:02d}:00")
            pts_ = dict(LANDMARKS)
            if spot not in pts_:
                pts_["Your custom spot"] = (lat, lon)
            wf = pd.DataFrame({"spot": list(pts_), "prob": predict(trip_rows(list(pts_.values()), [dow], [hour]))}).sort_values("prob")
            cur = spot if spot in LANDMARKS else "Your custom spot"
            fig = go.Figure(go.Bar(x=wf["prob"], y=wf["spot"], orientation="h",
                                   marker=dict(color=[ORANGE if s_ == cur else (BLUE if p_ >= thr_final else MUTED)
                                                      for s_, p_ in zip(wf["spot"], wf["prob"])]),
                                   text=[f"{p_:.0%}" for p_ in wf["prob"]], textposition="outside", cliponaxis=False,
                                   textfont=dict(color=INK2, size=10),
                                   hovertemplate="%{y}<br>P(high) %{x:.1%}<extra></extra>"))
            fig.add_vline(x=thr_final, line=dict(color=INK, width=1, dash="dot"))
            fig.update_xaxes(tickformat=".0%", range=[0, 1.15])
            fig.update_yaxes(tickfont=dict(size=10))
            show(base(fig, 380, legend=False), "pr_spots")

st.markdown(f"<div class='foot'>Every tab follows the model chosen in the filter bar. “Full test month” = all {N_TEST:,} "
            f"March 2016 trips; “150k-trip sample” = a {len(preds):,}-trip random sample (only XGBoost's per-area files were saved). · <a href='{REPO_URL}' target='_blank'>GitHub</a></div>",
            unsafe_allow_html=True)
