"""
NYC Yellow Taxi - High-fare prediction dashboard (Streamlit)
DATA-230 Group 9 · final presentation

Run locally:   streamlit run app/streamlit_app.py
Needs the files written by train_model.py in app/model_outputs/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.metrics import average_precision_score

OUT = Path(__file__).parent / "model_outputs"
NAVY, ORANGE, GREY, TEAL = "#1F3A5F", "#D9731A", "#A3ACB9", "#2A9D8F"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
AREA_ORDER = ["JFK Airport", "LaGuardia Airport", "Queens", "Brooklyn", "Bronx",
              "Other (Staten Is., NJ, edges)", "Manhattan: below 14th St",
              "Manhattan: 14th to 59th St", "Manhattan: above 59th St"]
PROB_SCALE = [[0, "#E8EDF3"], [0.35, "#9FB3C8"], [0.6, "#F4A259"], [1, "#B5470B"]]

st.set_page_config(page_title="NYC Taxi · High-fare prediction", page_icon="🚕", layout="wide")
st.markdown("""<style>
div[data-testid="stMetricValue"] {font-size: 1.9rem;}
.insight {background:#F5F7FA;border-left:4px solid #D9731A;padding:0.7rem 1rem;border-radius:4px;margin:0.3rem 0;}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- data
@st.cache_data
def load_tables():
    meta = json.loads((OUT / "metadata.json").read_text())
    metrics = pd.read_csv(OUT / "metrics.csv")
    curves = pd.read_csv(OUT / "curves.csv")
    importance = pd.read_csv(OUT / "importance.csv")
    preds = pd.read_csv(OUT / "predictions_test.csv")
    preds["weekday"] = pd.Categorical(preds["pickup_dow"].map(dict(enumerate(DAYS))), DAYS, ordered=True)
    shap_df = pd.read_csv(OUT / "shap_sample.csv") if (OUT / "shap_sample.csv").exists() else None
    return meta, metrics, curves, importance, preds, shap_df


@st.cache_resource
def load_model():
    return joblib.load(OUT / "model.joblib")


def style(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(size=13), legend=dict(orientation="h", y=-0.18))
    return fig


def confusion(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1)


def pct(x):
    return f"{x:.1%}"


if not (OUT / "metadata.json").exists():
    st.error("No model results found. Run `python train_model.py --input "
             "data/processed/yellow_taxi_clean_1.parquet` first; it writes app/model_outputs/.")
    st.stop()

meta, metrics, curves, importance, preds, shap_df = load_tables()
BEST = meta["best_model"]
MODELS = [m for m in metrics["model"].unique()]
ML_MODELS = metrics.loc[metrics["kind"] == "model", "model"].unique().tolist()

# --------------------------------------------------------------------------- sidebar
st.sidebar.title("🚕 Controls")
model = st.sidebar.selectbox("Model", MODELS, index=MODELS.index(BEST),
                             help="Best model is chosen by PR-AUC on the validation set.")
day_type = st.sidebar.radio("Day type", ["All days", "Weekdays", "Weekends"], horizontal=True)
default_thr = float(np.clip(round(meta["thresholds"].get(model, 0.5), 2), 0.05, 0.95))
thr = st.sidebar.slider("Decision threshold", 0.05, 0.95, default_thr, 0.01,
                        help="Trips with predicted probability ≥ threshold are called high-fare. "
                             "Default = threshold with the best F1 on the validation set.")
st.sidebar.divider()
st.sidebar.caption(
    f"**High-fare** = fare above ${meta['high_fare_cutoff']:.2f} "
    f"(80th percentile of training fares).  \n**Split:** {meta['split']}.  \n"
    f"**Test trips shown:** {len(preds):,} of {meta['test_rows']:,}.  \n"
    f"**Inputs:** pickup time, weekday, pickup location, passengers, vendor. "
    f"No distance, duration or dropoff (unknown at pickup).")
st.sidebar.caption("Repo: github.com/vamsikrishnabethapudi02-web/nyc-taxi-project")
if sklearn.__version__ != meta["sklearn_version"]:
    st.sidebar.warning(f"Model trained with scikit-learn {meta['sklearn_version']}, "
                       f"running {sklearn.__version__}. Install the same version if predictions fail.")

pf = preds if day_type == "All days" else preds[preds["is_weekend"] == (1 if day_type == "Weekends" else 0)]
pcol = f"prob__{model}"
y, p = pf["high_fare"].to_numpy(), pf[pcol].to_numpy()
live = confusion(y, p, thr)

# --------------------------------------------------------------------------- header
st.title("Will this NYC taxi trip be high-fare?")
st.markdown("Predicting a **high-fare trip using only what is known at pickup**: time, day and place. "
            "Group 9 · DATA-230 · NYC TLC yellow taxi trips, Jan 2015 and Jan–Mar 2016.")

tabs = st.tabs(["📊 Overview", "🎯 Model performance", "🗺️ Where & when", "🔍 Explainability", "🧮 Trip predictor"])

# =========================================================================== 1 overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Recall (high-fare found)", pct(live["recall"]))
    c[1].metric("Precision", pct(live["precision"]))
    c[2].metric("F1", f"{live['f1']:.3f}")
    c[3].metric("PR-AUC", f"{average_precision_score(y, p):.3f}" if len(np.unique(y)) > 1 else "–",
                help="Area under the precision-recall curve. A random guess scores the base rate.")
    c[4].metric("High-fare base rate", pct(y.mean()), help="Share of test trips that are high-fare.")
    st.caption(f"{model} · {day_type.lower()} · threshold {thr:.2f} · March 2016 test trips")

    left, right = st.columns([3, 2])
    with left:
        subset = st.radio("Compare models on", ["All trips", "Non-airport trips", "Manhattan only"],
                          horizontal=True)
        m = metrics[metrics["subset"] == subset].melt(
            id_vars="model", value_vars=["f1", "pr_auc", "recall", "precision"], var_name="metric")
        m["metric"] = m["metric"].map({"f1": "F1", "pr_auc": "PR-AUC", "recall": "Recall", "precision": "Precision"})
        fig = px.bar(m, x="value", y="model", color="metric", barmode="group", orientation="h",
                     color_discrete_sequence=[NAVY, ORANGE, TEAL, GREY], text_auto=".2f",
                     title=f"Model comparison · {subset.lower()} (test set)")
        fig.update_layout(yaxis_title="", xaxis_title="", xaxis_range=[0, 1])
        st.plotly_chart(style(fig, 430), use_container_width=True)
    with right:
        st.subheader("What the results say")
        g = metrics.set_index(["model", "subset"])
        base = "Baseline: airport pickup = high-fare"
        notes = []
        if (base, "All trips") in g.index and (BEST, "All trips") in g.index:
            b, best = g.loc[(base, "All trips")], g.loc[(BEST, "All trips")]
            notes.append(f"The simple <b>airport rule</b> catches {pct(b.recall)} of high-fare trips "
                         f"(precision {pct(b.precision)}). <b>{BEST}</b> finds {pct(best.recall)} "
                         f"at {pct(best.precision)} precision"
                         + (", so time and location add signal beyond the airports." if best.recall > b.recall else "."))
        if (BEST, "Non-airport trips") in g.index:
            na = g.loc[(BEST, "Non-airport trips")]
            notes.append(f"On <b>non-airport trips</b>, where only {pct(na.positive_rate)} are high-fare, "
                         f"the model reaches PR-AUC {na.pr_auc:.2f} against {na.positive_rate:.2f} for a random guess.")
        top = importance.iloc[0]
        second = importance.iloc[1]
        loc = {"pickup_area", "pickup_latitude", "pickup_longitude"}
        tail = ("Where you get in matters more than when." if top.feature in loc
                else "Timing matters as much as location.")
        notes.append(f"Most important input: <b>{top.feature}</b>, then <b>{second.feature}</b>. {tail}")
        var = f"{BEST} + RatecodeID"
        if (var, "All trips") in g.index:
            notes.append(f"Adding <b>RatecodeID</b> changes PR-AUC from {g.loc[(BEST, 'All trips')].pr_auc:.3f} "
                         f"to {g.loc[(var, 'All trips')].pr_auc:.3f}. We leave it out: rate code 2 is the JFK flat fare, "
                         f"so it partly encodes the answer.")
        for n in notes:
            st.markdown(f"<div class='insight'>{n}</div>", unsafe_allow_html=True)
    with st.expander("Full metrics table"):
        show = metrics[["model", "subset", "threshold", "precision", "recall", "f1", "pr_auc", "roc_auc",
                        "positive_rate", "n"]].round(3)
        st.dataframe(show, use_container_width=True, hide_index=True)

# =========================================================================== 2 performance
with tabs[1]:
    a, b = st.columns(2)
    with a:
        pr = curves[curves["curve"] == "PR"]
        fig = px.line(pr, x="x", y="y", color="model", title="Precision–recall curves (all test trips)",
                      color_discrete_sequence=[GREY, NAVY, TEAL, ORANGE, "#8E5572"],
                      hover_data={"threshold": ":.2f"})
        fig.add_hline(y=preds["high_fare"].mean(), line_dash="dot", line_color=GREY,
                      annotation_text="random guess", annotation_position="bottom right")
        fig.add_scatter(x=[live["recall"]], y=[live["precision"]], mode="markers",
                        marker=dict(size=14, color=ORANGE, line=dict(color="black", width=1)),
                        name=f"{model} @ {thr:.2f}")
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1.02])
        st.plotly_chart(style(fig, 420), use_container_width=True)
    with b:
        roc = curves[curves["curve"] == "ROC"]
        fig = px.line(roc, x="x", y="y", color="model", title="ROC curves",
                      color_discrete_sequence=[GREY, NAVY, TEAL, ORANGE, "#8E5572"])
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dot", color=GREY))
        fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
        st.plotly_chart(style(fig, 420), use_container_width=True)

    a, b = st.columns(2)
    with a:
        z = np.array([[live["tn"], live["fp"]], [live["fn"], live["tp"]]])
        rowpct = z / np.clip(z.sum(axis=1, keepdims=True), 1, None)
        text = [[f"{z[i, j]:,}<br>({rowpct[i, j]:.0%})" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=rowpct, x=["Predicted: not high", "Predicted: high-fare"],
                                   y=["Actual: not high", "Actual: high-fare"], text=text,
                                   texttemplate="%{text}", colorscale=[[0, "#F5F7FA"], [1, NAVY]],
                                   showscale=False, textfont=dict(size=16)))
        fig.update_layout(title=f"Confusion matrix · {model} · threshold {thr:.2f}", yaxis_autorange="reversed")
        st.plotly_chart(style(fig, 400), use_container_width=True)
    with b:
        grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
        tr = pd.DataFrame([{"threshold": t, **{k: v for k, v in confusion(y, p, t).items()
                                                if k in ("precision", "recall", "f1")}} for t in grid])
        tr = tr.melt("threshold", var_name="metric")
        fig = px.line(tr, x="threshold", y="value", color="metric", title="Choosing the threshold: the trade-off",
                      color_discrete_map={"precision": NAVY, "recall": ORANGE, "f1": TEAL})
        fig.add_vline(x=thr, line_dash="dash", line_color="black", annotation_text=f"current {thr:.2f}")
        fig.update_layout(yaxis_range=[0, 1.02], yaxis_title="", xaxis_title="Threshold")
        st.plotly_chart(style(fig, 400), use_container_width=True)
    st.markdown("<div class='insight'>Accuracy is misleading here: always answering <i>not high-fare</i> is "
                f"right {pct(1 - preds['high_fare'].mean())} of the time and finds nothing. So we judge models by "
                "recall, precision, F1 and PR-AUC. Move the threshold in the sidebar: a lower threshold finds more "
                "high-fare trips but raises more false alarms.</div>", unsafe_allow_html=True)

# =========================================================================== 3 where & when
with tabs[2]:
    a, b = st.columns(2)
    with a:
        ar = pf.groupby("pickup_area").agg(actual=("high_fare", "mean"), predicted=(pcol, "mean"),
                                           trips=("high_fare", "size")).reset_index()
        ar["pickup_area"] = pd.Categorical(ar["pickup_area"], [x for x in AREA_ORDER if x in set(ar.pickup_area)]
                                           + sorted(set(ar.pickup_area) - set(AREA_ORDER)), ordered=True)
        ar = ar.sort_values("pickup_area", ascending=False).melt(["pickup_area", "trips"], var_name="series")
        ar["series"] = ar["series"].map({"actual": "Actual high-fare share", "predicted": "Average predicted probability"})
        fig = px.bar(ar, x="value", y="pickup_area", color="series", barmode="group", orientation="h",
                     color_discrete_sequence=[NAVY, ORANGE], text_auto=".0%", hover_data={"trips": ":,"},
                     title="By pickup area: actual vs predicted")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_title="", xaxis_title="")
        st.plotly_chart(style(fig, 460), use_container_width=True)
    with b:
        area_pick = st.multiselect("Pickup areas for the time charts", AREA_ORDER,
                                   default=[x for x in AREA_ORDER if x.startswith("Manhattan")],
                                   help="Default is Manhattan, where 9 in 10 trips start and the problem is hardest.")
        sub = pf[pf["pickup_area"].isin(area_pick)] if area_pick else pf
        hr = sub.groupby("pickup_hour").agg(actual=("high_fare", "mean"), predicted=(pcol, "mean")).reset_index()
        hr = hr.melt("pickup_hour", var_name="series")
        hr["series"] = hr["series"].map({"actual": "Actual high-fare share", "predicted": "Average predicted probability"})
        fig = px.line(hr, x="pickup_hour", y="value", color="series", markers=True,
                      color_discrete_sequence=[NAVY, ORANGE], title="By pickup hour: actual vs predicted")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="Pickup hour", yaxis_title="",
                          xaxis=dict(tickmode="linear", dtick=2))
        st.plotly_chart(style(fig, 380), use_container_width=True)

    a, b = st.columns([2, 3])
    with a:
        hm = sub.pivot_table(index="weekday", columns="pickup_hour", values=pcol, aggfunc="mean", observed=False)
        fig = px.imshow(hm, color_continuous_scale=PROB_SCALE, aspect="auto",
                        labels=dict(color="Avg. prob.", x="Pickup hour", y=""),
                        title="Predicted high-fare probability by weekday and hour")
        st.plotly_chart(style(fig, 430), use_container_width=True)
    with b:
        color_by = st.radio("Colour map by", ["Predicted probability", "Model outcome"], horizontal=True)
        pts = pf.sample(n=min(8000, len(pf)), random_state=1).copy()
        pred_hi = pts[pcol] >= thr
        pts["outcome"] = np.select(
            [pred_hi & (pts.high_fare == 1), pred_hi & (pts.high_fare == 0), ~pred_hi & (pts.high_fare == 1)],
            ["Correct: high-fare", "False alarm", "Missed high-fare"], "Correct: not high")
        kw = dict(lat="pickup_latitude", lon="pickup_longitude", zoom=10.2, height=430,
                  center=dict(lat=40.735, lon=-73.92), opacity=0.55,
                  hover_data={"pickup_area": True, "pickup_hour": True, "fare_amount": ":$.2f", pcol: ":.2f",
                              "pickup_latitude": False, "pickup_longitude": False})
        if color_by == "Predicted probability":
            kw.update(color=pcol, color_continuous_scale=PROB_SCALE, range_color=(0, 1))
        else:
            kw.update(color="outcome", color_discrete_map={"Correct: high-fare": NAVY, "False alarm": ORANGE,
                                                           "Missed high-fare": "#C0392B", "Correct: not high": "#D5DBE3"})
        if hasattr(px, "scatter_map"):
            fig = px.scatter_map(pts, map_style="carto-positron", **kw)
        else:
            fig = px.scatter_mapbox(pts, mapbox_style="carto-positron", **kw)
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0), title="Pickup map (8,000 test trips)",
                          legend=dict(orientation="h", y=-0.05))
        st.plotly_chart(fig, use_container_width=True)
    gap = pf.groupby("pickup_area").agg(a=("high_fare", "mean"), q=(pcol, "mean"))
    gap["d"] = (gap["q"] - gap["a"]).abs()
    peak = sub.groupby("pickup_hour")[pcol].mean()
    low = peak.idxmin()
    st.markdown(f"<div class='insight'>In the selected areas the predicted high-fare chance is highest at "
                f"<b>{peak.idxmax()}:00</b> ({pct(peak.max())}) and lowest at <b>{low}:00</b> ({pct(peak.min())}). "
                f"The largest gap between predicted and actual is in <b>{gap['d'].idxmax()}</b> "
                f"({pct(gap.loc[gap['d'].idxmax(), 'q'])} predicted vs {pct(gap.loc[gap['d'].idxmax(), 'a'])} actual). "
                f"At pickup, a long ride from Manhattan to the airport looks the same as a short hop, "
                f"which limits any pickup-only model.</div>", unsafe_allow_html=True)

# =========================================================================== 4 explainability
with tabs[3]:
    a, b = st.columns([2, 3])
    with a:
        imp = importance.sort_values("importance")
        fig = px.bar(imp, x="importance", y="feature", orientation="h", error_x="std",
                     color_discrete_sequence=[NAVY], title=f"Permutation importance · {BEST}")
        fig.update_layout(xaxis_title="Drop in PR-AUC when the input is shuffled", yaxis_title="")
        st.plotly_chart(style(fig, 430), use_container_width=True)
        st.caption("Each input is shuffled in turn; the bigger the drop in PR-AUC, the more the model relies on it. "
                   "Pickup area and latitude/longitude describe the same thing, so they share credit.")
    with b:
        if shap_df is not None:
            feats = [c[len("shap_"):] for c in shap_df.columns if c.startswith("shap_")]
            order = shap_df[[f"shap_{f}" for f in feats]].abs().mean().sort_values().index.str[5:].tolist()
            rows = []
            for f in order:
                v = shap_df[f"value_{f}"]
                rank = (pd.factorize(v)[0] / max(v.nunique() - 1, 1) if v.dtype == object
                        else v.rank(pct=True))
                rows.append(pd.DataFrame({"feature": f, "shap": shap_df[f"shap_{f}"], "value": v.astype(str),
                                          "level": rank}))
            bee = pd.concat(rows)
            bee["y"] = bee["feature"].map({f: i for i, f in enumerate(order)}) + np.random.default_rng(0).uniform(-0.3, 0.3, len(bee))
            fig = px.scatter(bee, x="shap", y="y", color="level", hover_data={"feature": True, "value": True, "y": False,
                                                                             "level": False},
                             color_continuous_scale=[[0, "#3B6EA5"], [1, ORANGE]],
                             title="SHAP summary: how each input pushes a trip toward high-fare")
            fig.update_traces(marker=dict(size=4, opacity=0.6))
            fig.update_layout(yaxis=dict(tickmode="array", tickvals=list(range(len(order))), ticktext=order, title=""),
                              xaxis_title="SHAP value (→ more likely high-fare)",
                              coloraxis_colorbar=dict(title="Input value", tickvals=[0, 1], ticktext=["low", "high"]))
            fig.add_vline(x=0, line_color=GREY)
            st.plotly_chart(style(fig, 430), use_container_width=True)
        else:
            st.info("SHAP values were not produced. Run `pip install shap` and re-run train_model.py "
                    "to add the SHAP summary and dependence plots here.")

    if shap_df is not None:
        a, b = st.columns(2)
        with a:
            d = shap_df.groupby("value_pickup_area")["shap_pickup_area"].mean().sort_values().reset_index()
            fig = px.bar(d, x="shap_pickup_area", y="value_pickup_area", orientation="h",
                         color="shap_pickup_area", color_continuous_scale=[[0, "#3B6EA5"], [0.5, "#E8EDF3"], [1, ORANGE]],
                         color_continuous_midpoint=0, title="SHAP: effect of pickup area")
            fig.update_layout(yaxis_title="", xaxis_title="Average SHAP value", coloraxis_showscale=False)
            st.plotly_chart(style(fig, 380), use_container_width=True)
        with b:
            fig = px.box(shap_df, x="value_pickup_hour", y="shap_pickup_hour", color_discrete_sequence=[NAVY],
                         title="SHAP: effect of pickup hour")
            fig.add_hline(y=0, line_color=GREY)
            fig.update_layout(xaxis_title="Pickup hour", yaxis_title="SHAP value")
            st.plotly_chart(style(fig, 380), use_container_width=True)

    var = f"{BEST} + RatecodeID"
    if var in metrics["model"].values:
        cmp_ = metrics[(metrics["model"].isin([BEST, var])) & (metrics["subset"] == "All trips")][
            ["model", "precision", "recall", "f1", "pr_auc"]].round(3)
        st.markdown("**Leakage check: what if we add RatecodeID?**")
        st.dataframe(cmp_, hide_index=True, use_container_width=True)
        st.caption("Rate code 2 is the JFK flat fare, which almost fixes the fare in advance. "
                   "We report the model without it, so it learns from time and place only.")

# =========================================================================== 5 predictor
with tabs[4]:
    st.subheader("Try a trip")
    try:
        mdl = load_model()
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load model.joblib ({e}). Install scikit-learn {meta['sklearn_version']}.")
        st.stop()
    cent = meta["area_centroids"]
    areas = [x for x in AREA_ORDER if x in cent] + sorted(set(cent) - set(AREA_ORDER))
    c = st.columns(5)
    area = c[0].selectbox("Pickup area", areas, index=areas.index("Manhattan: 14th to 59th St")
                          if "Manhattan: 14th to 59th St" in areas else 0)
    day = c[1].selectbox("Day", DAYS, index=4)
    hour = c[2].slider("Pickup hour", 0, 23, 18)
    pax = c[3].selectbox("Passengers", [1, 2, 3, 4, 5, 6])
    vendor = c[4].selectbox("Vendor", meta["vendors"])
    thr_best = meta["thresholds"][BEST]

    def rows(areas_, hours_):
        out = []
        for a_ in areas_:
            for h_ in hours_:
                d_ = DAYS.index(day)
                out.append(dict(pickup_area=a_, VendorID=str(vendor), pickup_hour=h_, pickup_dow=d_,
                                is_weekend=int(d_ >= 5), year=2016, passenger_count=pax,
                                pickup_latitude=cent[a_][0], pickup_longitude=cent[a_][1]))
        return pd.DataFrame(out)[meta["features"]]

    prob = float(mdl.predict_proba(rows([area], [hour]))[:, 1][0])
    a, b = st.columns([1, 2])
    with a:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number=dict(suffix="%"),
            title=dict(text="Chance of a high-fare trip"),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=ORANGE if prob >= thr_best else NAVY),
                       threshold=dict(line=dict(color="black", width=3), value=thr_best * 100))))
        st.plotly_chart(style(fig, 300), use_container_width=True)
        verdict = "HIGH-FARE" if prob >= thr_best else "NOT high-fare"
        st.markdown(f"<div class='insight'>Prediction: <b>{verdict}</b> "
                    f"(threshold {thr_best:.2f}, model: {BEST}).</div>", unsafe_allow_html=True)
        similar = preds[(preds.pickup_area == area) & (preds.pickup_hour.between(hour - 1, hour + 1))]
        if len(similar) >= 30:
            st.caption(f"Reality check: {pct(similar.high_fare.mean())} of {len(similar):,} March 2016 test trips "
                       f"from this area at {hour - 1}–{hour + 1}h were high-fare.")
    with b:
        h = rows([area], range(24))
        h["prob"] = mdl.predict_proba(h)[:, 1]
        fig = px.line(h, x="pickup_hour", y="prob", markers=True, color_discrete_sequence=[NAVY],
                      title=f"What if you left at a different hour? ({area}, {day})")
        fig.add_hline(y=thr_best, line_dash="dash", line_color=ORANGE, annotation_text="threshold")
        fig.add_scatter(x=[hour], y=[prob], mode="markers", marker=dict(size=14, color=ORANGE), name="your trip")
        fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0, 1], xaxis_title="Pickup hour", yaxis_title="",
                          showlegend=False, xaxis=dict(tickmode="linear", dtick=2))
        st.plotly_chart(style(fig, 300), use_container_width=True)
    ar = rows(areas, [hour])
    ar["prob"] = mdl.predict_proba(ar)[:, 1]
    ar["call"] = np.where(ar["prob"] >= thr_best, "High-fare", "Not high-fare")
    fig = px.bar(ar.sort_values("prob"), x="prob", y="pickup_area", orientation="h", color="call",
                 color_discrete_map={"High-fare": ORANGE, "Not high-fare": NAVY}, text_auto=".0%",
                 title=f"What if you were picked up somewhere else? ({day}, {hour}:00)")
    fig.add_vline(x=thr_best, line_dash="dash", line_color="black")
    fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, 1], yaxis_title="", xaxis_title="")
    st.plotly_chart(style(fig, 380), use_container_width=True)
    st.caption("The predictor uses the area's typical pickup point. Same model as the rest of the dashboard; "
               "the what-if charts show how much location versus time changes the answer.")
