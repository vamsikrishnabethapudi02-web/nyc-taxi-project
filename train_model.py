#!/usr/bin/env python3
"""
train_model.py  -  ML part of the NYC Yellow Taxi project (Member 1).

Question: will a trip be HIGH-FARE (fare_amount above the 80th percentile, $16.00),
using ONLY what is known at pickup?

What it does
  1. loads the clean parquet (11.5M trips) and assigns pickup areas (same rules as the EDA notebook)
  2. TIME split: train = Jan 2015 - Feb 2016, test = March 2016 (the model never sees the test month)
  3. trains baselines + 3 models, tunes the decision threshold on a validation set
  4. ablations: with vs without rate code, class weights vs SMOTE vs undersampling vs nothing
  5. explainability: SHAP (XGBoost) + permutation importance, grouped by feature
  6. writes everything the team needs:
       app/model_outputs/   metrics.csv, predictions_test.csv, importance.csv, model.joblib, ... (Streamlit + Power BI)
       figures/ml_*.png     12 ML figures for the slides and the report
       ml_results_summary.md  + the printed results block you paste into the group chat

Run (Colab, GPU runtime recommended; CPU also works, just slower):
    !pip -q install xgboost imbalanced-learn pyarrow
    !python train_model.py --data /content/drive/MyDrive/nyc-taxi/yellow_taxi_clean.parquet

Quick test on a small slice:   python train_model.py --data <file> --quick 500000
"""
import argparse
import json
import platform
import shutil
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "app"))
import taxi_model_utils as U  # noqa: E402

try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:                                   # fallback so the script still runs without xgboost
    HAVE_XGB = False
    from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 42
HIGH_FARE_QUANTILE = 0.80
TEST_START = pd.Timestamp("2016-03-01")
BLUE, ORANGE, GREY, RED, TEAL, GOLD = "#0072B2", "#E69F00", "#9AA0A6", "#D55E00", "#0F7B83", "#F2B705"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
                     "font.family": "DejaVu Sans"})

M_BASE2 = "Baseline: airport pickup = high-fare"
M_BASE0, M_BASE1, M_LR, M_RF, M_GB = ("Always 'not high-fare'", "Pickup-area lookup", "Logistic regression",
                                      "Random forest", "XGBoost" if HAVE_XGB else "Gradient boosting")
MODEL_COLORS = {M_BASE0: GREY, M_BASE1: "#C9B79C", M_LR: BLUE, M_RF: ORANGE, M_GB: TEAL}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================================
# 1. Data
# ============================================================================================
def find_data(arg):
    if arg:
        return Path(arg)
    cands = []
    for d in [ROOT / "data" / "processed", Path("/content/drive/MyDrive/nyc-taxi"), Path("/content"), ROOT]:
        if d.exists():
            cands += sorted(d.glob("yellow_taxi_clean*.parquet"))
    cands = [c for c in cands if "sample" not in c.name]
    if not cands:
        sys.exit("No clean parquet found. Pass it with --data /path/to/yellow_taxi_clean.parquet")
    return cands[0]


def load_data(path, quick):
    need = ["tpep_pickup_datetime", "pickup_longitude", "pickup_latitude", "fare_amount",
            "ratecodeid", "passenger_count", "vendorid"]
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        names = pq.ParquetFile(path).schema.names
        lc = {n.lower(): n for n in names}
        miss = [c for c in need if c not in lc]
        if miss:
            sys.exit(f"Missing columns in {path.name}: {miss}. Found: {names}")
        df = pd.read_parquet(path, columns=[lc[c] for c in need]).rename(columns={lc[c]: c for c in need})
    else:
        df = pd.read_csv(path, usecols=lambda c: c.lower() in need, parse_dates=["tpep_pickup_datetime"])
        df.columns = [c.lower() for c in df.columns]
    if quick and quick < len(df):
        df = df.sample(quick, random_state=SEED).reset_index(drop=True)
    return df


def prepare(df):
    t = df["tpep_pickup_datetime"]
    df["pickup_hour"] = t.dt.hour.astype("int8")
    df["pickup_dow"] = t.dt.dayofweek.astype("int8")
    df["is_2016"] = (t.dt.year == 2016).astype("int8")
    df["pickup_area"] = U.assign_area(df["pickup_latitude"], df["pickup_longitude"])
    return df


# ============================================================================================
# 2. Metrics helpers
# ============================================================================================
def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    i = int(np.nanargmax(f1))
    return float(th[i])


def evaluate(y, p, thr):
    yhat = p >= thr
    tp = int((yhat & (y == 1)).sum()); fp = int((yhat & (y == 0)).sum())
    fn = int((~yhat & (y == 1)).sum()); tn = int((~yhat & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"n_test": int(len(y)), "positive_share": round(float(y.mean()), 4), "threshold": round(float(thr), 4),
            "accuracy": round((tp + tn) / len(y), 4), "balanced_accuracy": round(float(balanced_accuracy_score(y, yhat)), 4),
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(prec + rec, 1e-12), 4),
            "pr_auc": round(float(average_precision_score(y, p)), 4),
            "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(np.unique(p)) > 1 else 0.5,
            "mcc": round(float(matthews_corrcoef(y, yhat)), 4) if yhat.any() else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def group_stats(te, by, p_col="p", thr=0.5):
    g = te.assign(flag=(te[p_col] >= thr).astype("int8"))
    g["tp"] = g["flag"] & g["y"]; g["fp"] = g["flag"] & (1 - g["y"]); g["fn"] = (1 - g["flag"]) & g["y"]
    s = g.groupby(by, observed=True).agg(trips=("y", "size"), actual_rate=("y", "mean"), predicted_rate=(p_col, "mean"),
                                         flagged_rate=("flag", "mean"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum")).reset_index()
    s["precision"] = s["tp"] / np.maximum(s["tp"] + s["fp"], 1)
    s["recall"] = s["tp"] / np.maximum(s["tp"] + s["fn"], 1)
    s["f1"] = 2 * s["precision"] * s["recall"] / np.maximum(s["precision"] + s["recall"], 1e-12)
    return s


# ============================================================================================
# 3. Models
# ============================================================================================
def fit_gb(Xtr, ytr, Xva, yva, weighted, device, n_est=600, early=True):
    """Gradient boosting: XGBoost (GPU if available) or sklearn HistGradientBoosting as a fallback."""
    if HAVE_XGB:
        spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1)) if weighted else 1.0
        m = xgb.XGBClassifier(n_estimators=n_est, learning_rate=0.1, max_depth=8, min_child_weight=5, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", device=device, eval_metric="aucpr",
                              scale_pos_weight=spw, early_stopping_rounds=30 if early else None,
                              random_state=SEED, n_jobs=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)] if early else None, verbose=False)
        return m
    m = HistGradientBoostingClassifier(max_iter=min(n_est, 300), learning_rate=0.1, max_depth=8,
                                       class_weight="balanced" if weighted else None, early_stopping=early,
                                       random_state=SEED)
    return m.fit(Xtr, ytr)


def score(m, X):
    return m.predict_proba(X)[:, 1]


def calibrated(s_val, y_val, *others):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_val, y_val)
    return iso, [iso.predict(s_val)] + [iso.predict(o) for o in others]


# ============================================================================================
# 4. Main
# ============================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--input", dest="data", help="clean parquet (default: searches data/processed and the Colab Drive folder)")
    ap.add_argument("--out", default=str(ROOT / "app" / "model_outputs"))
    ap.add_argument("--fig", default=str(ROOT / "figures"))
    ap.add_argument("--quick", type=int, default=0, help="use a random subset of N rows (for a fast test run)")
    ap.add_argument("--cutoff", type=float, default=0, help="high-fare cut-off in $ (default: 80th percentile of all clean fares, $16.00 in our data)")
    ap.add_argument("--split", choices=["time", "random"], default="time")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--rf-rows", type=int, default=300_000)
    ap.add_argument("--lr-rows", type=int, default=1_500_000)
    ap.add_argument("--abl-rows", type=int, default=300_000, help="train rows for the imbalance-handling comparison")
    ap.add_argument("--pred-rows", type=int, default=300_000, help="rows written to predictions_test.csv")
    ap.add_argument("--md", default=str(ROOT / "ml_results_summary.md"), help="where to write the markdown summary")
    ap.add_argument("--dev-label", default="", help="prefix shown in outputs when running on test/stand-in data")
    a = ap.parse_args()
    OUT, FIG = Path(a.out), Path(a.fig)
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    T0 = time.time()
    device = a.device if a.device != "auto" else ("cuda" if shutil.which("nvidia-smi") else "cpu")
    rng = np.random.RandomState(SEED)

    # ---------------------------------------------------------------- data + target + split
    path = find_data(a.data)
    log(f"Loading {path} ...")
    df = prepare(load_data(path, a.quick))
    n_all = len(df)
    if a.split == "time":
        is_test = (df["tpep_pickup_datetime"] >= TEST_START).to_numpy()
        if is_test.mean() < 0.05 or is_test.mean() > 0.6:
            log("WARNING: no usable March-2016 test month in this data, falling back to a random 25% test split")
            a.split = "random"
    if a.split == "random":
        is_test = rng.rand(n_all) < 0.25
    # Same definition as the EDA notebook (03_eda_part2) and the mid-presentation: 80th percentile of ALL clean fares = $16.00.
    # It is one fixed number that defines the label (it was set in the EDA before any modelling); --cutoff pins it explicitly.
    fare_thr = float(a.cutoff) if a.cutoff else float(df["fare_amount"].quantile(HIGH_FARE_QUANTILE))
    df["y"] = (df["fare_amount"] > fare_thr).astype("int8")
    log(f"{n_all:,} trips | high-fare = fare > ${fare_thr:.2f} | positive share {df['y'].mean():.1%} | device {device}"
        f" | xgboost {'yes' if HAVE_XGB else 'NO (using sklearn HistGradientBoosting)'}")

    tr_idx, te_idx = np.where(~is_test)[0], np.where(is_test)[0]
    is_val = rng.rand(len(tr_idx)) < 0.10                       # 10% of train for early stopping / threshold / calibration
    va_idx, tr_idx = tr_idx[is_val], tr_idx[~is_val]
    split_desc = ("train Jan 2015 - Feb 2016, test March 2016 (time split)" if a.split == "time"
                  else "random 75/25 split (stand-in data)")
    log(f"Split: {split_desc} | train {len(tr_idx):,} | val {len(va_idx):,} | test {len(te_idx):,}")

    y_all = df["y"].to_numpy()
    ytr, yva, yte = y_all[tr_idx], y_all[va_idx], y_all[te_idx]
    te = df.iloc[te_idx][["pickup_hour", "pickup_dow", "pickup_area", "ratecodeid", "pickup_latitude", "pickup_longitude",
                          "passenger_count", "fare_amount", "tpep_pickup_datetime", "vendorid", "y"]].reset_index(drop=True)
    te["is_weekend"] = (te["pickup_dow"] >= 5).astype("int8")

    # ---------------------------------------------------------------- feature matrices
    log("Building features ...")
    Xt = U.build_features(df, "tree", with_ratecode=False)
    cols = list(Xt.columns)
    Xtr, Xva, Xte = Xt.iloc[tr_idx], Xt.iloc[va_idx], Xt.iloc[te_idx]

    results, P = [], {}                      # metric rows; calibrated test probabilities per model

    def add(name, fs, exp, y, p, thr, **extra):
        r = {"experiment": exp, "model": name, "feature_set": fs, "subset": extra.pop("subset", "all test trips")}
        r.update(evaluate(y, p, thr)); r.update(extra); results.append(r); return r

    # ---------------------------------------------------------------- baselines
    log("Baselines ...")
    add(M_BASE0, "none", "model_comparison", yte, np.zeros(len(yte)), 0.5, train_rows=0, train_sec=0)
    area_rate = pd.Series(ytr).groupby(df["pickup_area"].to_numpy()[tr_idx]).mean()
    p_va_a = df["pickup_area"].iloc[va_idx].map(area_rate).fillna(ytr.mean()).to_numpy()
    p_te_a = te["pickup_area"].map(area_rate).fillna(ytr.mean()).to_numpy()
    thr_a = best_threshold(yva, p_va_a)
    add(M_BASE1, "pickup area only", "model_comparison", yte, p_te_a, thr_a, train_rows=len(tr_idx), train_sec=0)
    P[M_BASE1] = p_te_a
    AIRPORTS = ["JFK Airport", "LaGuardia Airport"]
    p_va_air = df["pickup_area"].iloc[va_idx].isin(AIRPORTS).to_numpy().astype(float)
    p_te_air = te["pickup_area"].isin(AIRPORTS).to_numpy().astype(float)
    add(M_BASE2, "airport pickup rule", "model_comparison", yte, p_te_air, 0.5, train_rows=0, train_sec=0)
    PV = {}

    # ---------------------------------------------------------------- logistic regression (baseline model)
    log("Logistic regression ...")
    t = time.time()
    Xl = U.build_features(df, "linear", with_ratecode=False)
    sub = rng.choice(len(tr_idx), min(a.lr_rows, len(tr_idx)), replace=False)
    sc = StandardScaler().fit(Xl.iloc[tr_idx[sub]])
    lr = LogisticRegression(max_iter=300, class_weight="balanced", C=1.0).fit(sc.transform(Xl.iloc[tr_idx[sub]]), ytr[sub])
    s_va, s_te = lr.predict_proba(sc.transform(Xl.iloc[va_idx]))[:, 1], lr.predict_proba(sc.transform(Xl.iloc[te_idx]))[:, 1]
    _, (c_va, c_te) = calibrated(s_va, yva, s_te)
    add(M_LR, "pickup only", "model_comparison", yte, c_te, best_threshold(yva, c_va), train_rows=len(sub), train_sec=round(time.time() - t, 1))
    P[M_LR] = c_te; PV[M_LR] = c_va
    del Xl

    # ---------------------------------------------------------------- random forest
    log("Random forest ...")
    t = time.time()
    sub = rng.choice(len(tr_idx), min(a.rf_rows, len(tr_idx)), replace=False)
    rf = RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features=0.6, class_weight="balanced_subsample",
                                n_jobs=-1, random_state=SEED).fit(Xtr.iloc[sub], ytr[sub])
    s_va, s_te = rf.predict_proba(Xva)[:, 1], rf.predict_proba(Xte)[:, 1]
    _, (c_va, c_te) = calibrated(s_va, yva, s_te)
    add(M_RF, "pickup only", "model_comparison", yte, c_te, best_threshold(yva, c_va), train_rows=len(sub), train_sec=round(time.time() - t, 1))
    P[M_RF] = c_te; PV[M_RF] = c_va
    del rf

    # ---------------------------------------------------------------- gradient boosting (final model)
    log(f"{M_GB} (class weights, early stopping) ...")
    t = time.time()
    gb = fit_gb(Xtr, ytr, Xva, yva, weighted=True, device=device)
    s_va, s_te = score(gb, Xva), score(gb, Xte)
    iso, (c_va, c_te) = calibrated(s_va, yva, s_te)
    thr = best_threshold(yva, c_va)
    n_trees = int(getattr(gb, "best_iteration", getattr(gb, "n_iter_", 0)) or 0) + (1 if HAVE_XGB else 0)
    r_final = add(M_GB, "pickup only", "model_comparison", yte, c_te, thr, train_rows=len(tr_idx),
                  train_sec=round(time.time() - t, 1), trees=n_trees)
    P[M_GB] = c_te; PV[M_GB] = c_va
    te["score"], te["p"] = s_te, c_te
    te["pred"] = (c_te >= thr).astype("int8")
    log(f"  final model: F1 {r_final['f1']:.3f} | recall {r_final['recall']:.3f} | PR-AUC {r_final['pr_auc']:.3f} | threshold {thr:.3f}")

    # subset rows for the final model (standard-rate trips only, i.e. without the 'easy' flat-fare trips)
    std = (te["ratecodeid"] == 1).to_numpy()
    add(M_GB, "pickup only", "subset", yte[std], c_te[std], thr, subset="standard-rate trips only", train_rows=len(tr_idx), train_sec=0)

    # ---------------------------------------------------------------- ablation 1: rate code
    log(f"{M_GB} with rate code ...")
    t = time.time()
    Xr = U.build_features(df, "tree", with_ratecode=True)
    gb_r = fit_gb(Xr.iloc[tr_idx], ytr, Xr.iloc[va_idx], yva, weighted=True, device=device)
    s_va_r, s_te_r = score(gb_r, Xr.iloc[va_idx]), score(gb_r, Xr.iloc[te_idx])
    _, (c_va_r, c_te_r) = calibrated(s_va_r, yva, s_te_r)
    thr_r = best_threshold(yva, c_va_r)
    add(M_GB, "pickup + rate code", "ratecode_ablation", yte, c_te_r, thr_r, train_rows=len(tr_idx), train_sec=round(time.time() - t, 1))
    add(M_GB, "pickup + rate code", "ratecode_ablation", yte[std], c_te_r[std], thr_r, subset="standard-rate trips only", train_rows=len(tr_idx), train_sec=0)
    add(M_GB, "pickup only", "ratecode_ablation", yte, c_te, thr, train_rows=len(tr_idx), train_sec=0)
    add(M_GB, "pickup only", "ratecode_ablation", yte[std], c_te[std], thr, subset="standard-rate trips only", train_rows=len(tr_idx), train_sec=0)
    del Xr, gb_r

    # ---------------------------------------------------------------- ablation 2: imbalance handling
    log("Imbalance handling: none vs class weights vs undersampling vs SMOTE ...")
    sub = rng.choice(len(tr_idx), min(a.abl_rows, len(tr_idx)), replace=False)
    Xs, ys = Xtr.iloc[sub], ytr[sub]

    def abl(label, Xf, yf, weighted):
        t = time.time()
        m = fit_gb(Xf, yf, Xva, yva, weighted=weighted, device=device, n_est=200, early=False)
        sv, st = score(m, Xva), score(m, Xte)
        add(label, "pickup only", "imbalance_handling", yte, st, best_threshold(yva, sv), train_rows=len(yf), train_sec=round(time.time() - t, 1))

    abl("No handling", Xs, ys, False)
    abl("Class weights", Xs, ys, True)
    neg, pos = np.where(ys == 0)[0], np.where(ys == 1)[0]
    keep = np.concatenate([pos, rng.choice(neg, len(pos), replace=False)])
    abl("Random undersampling", Xs.iloc[keep], ys[keep], False)
    try:
        from imblearn.over_sampling import SMOTE
        Xsm, ysm = SMOTE(random_state=SEED).fit_resample(Xs.to_numpy(), ys)
        abl("SMOTE", pd.DataFrame(Xsm, columns=cols), ysm, False)
    except Exception as e:
        log(f"  SMOTE skipped ({type(e).__name__}: {e}). Run: pip install imbalanced-learn")
    del Xs

    # ---------------------------------------------------------------- explainability
    log("Explainability: SHAP + permutation importance ...")
    groups = U.group_columns(cols)
    n_sh = min(100_000, len(te_idx))
    sh_idx = rng.choice(len(te_idx), n_sh, replace=False)
    Xsh = Xte.iloc[sh_idx]
    contrib = None
    if HAVE_XGB:
        contrib = gb.get_booster().predict(xgb.DMatrix(Xsh, feature_names=cols), pred_contribs=True)
    # grouped permutation importance (drop in PR-AUC when a whole feature group is shuffled)
    n_pm = min(200_000, len(te_idx))
    pm_idx = rng.choice(len(te_idx), n_pm, replace=False)
    Xpm, ypm = Xte.iloc[pm_idx].reset_index(drop=True), yte[pm_idx]
    base_ap = average_precision_score(ypm, score(gb, Xpm))
    perm = {}
    for g, idx in groups.items():
        drops = []
        for rep in range(3):
            Xp = Xpm.copy()
            order = rng.permutation(n_pm)
            Xp.iloc[:, idx] = Xpm.iloc[order, idx].to_numpy()
            drops.append(base_ap - average_precision_score(ypm, score(gb, Xp)))
        perm[g] = (float(np.mean(drops)), float(np.std(drops)))
    imp = pd.DataFrame({"feature_group": list(perm), "perm_pr_auc_drop": [v[0] for v in perm.values()],
                        "perm_std": [v[1] for v in perm.values()]})
    if contrib is not None:
        gs = {g: contrib[:, idx].sum(axis=1) for g, idx in groups.items()}
        imp["shap_mean_abs"] = imp["feature_group"].map({g: float(np.abs(v).mean()) for g, v in gs.items()})
        imp["shap_share_pct"] = (imp["shap_mean_abs"] / imp["shap_mean_abs"].sum() * 100).round(2)
    else:
        gs = None
        imp["shap_mean_abs"] = np.nan; imp["shap_share_pct"] = np.nan
    imp["model"] = M_GB
    imp["feature_set"] = "pickup only"
    rank_col = "shap_mean_abs" if contrib is not None else "perm_pr_auc_drop"
    imp = imp.sort_values(rank_col, ascending=False).reset_index(drop=True)
    imp.insert(0, "rank", imp.index + 1)

    # raw-input importance in the format the Streamlit app reads (lat and lon separately, area as one input)
    raw_of = lambda c: ("pickup_area" if c.startswith("area_") else
                        {"vendor_2": "VendorID", "is_2016": "year", "pickup_lat": "pickup_latitude", "pickup_lon": "pickup_longitude"}.get(c, c))
    raw_groups = {}
    for i, c in enumerate(cols):
        raw_groups.setdefault(raw_of(c), []).append(i)
    raw_perm = {}
    for g, idx in raw_groups.items():
        drops = []
        for rep_ in range(5):
            Xp = Xpm.copy(); order = rng.permutation(n_pm)
            Xp.iloc[:, idx] = Xpm.iloc[order, idx].to_numpy()
            drops.append(base_ap - average_precision_score(ypm, score(gb, Xp)))
        raw_perm[g] = (float(np.mean(drops)), float(np.std(drops)))
    imp_app = pd.DataFrame({"feature": list(raw_perm), "importance": [v[0] for v in raw_perm.values()],
                            "std": [v[1] for v in raw_perm.values()]}).sort_values("importance", ascending=False)

    # ---------------------------------------------------------------- tables for Streamlit / Power BI
    log("Writing tables and model ...")
    metrics = pd.DataFrame(results)
    metrics.insert(0, "run_label", a.dev_label or "final")
    metrics.to_csv(OUT / "metrics_detailed.csv", index=False)
    imp.to_csv(OUT / "importance_groups.csv", index=False)
    imp_app.to_csv(OUT / "importance.csv", index=False)

    # ---- files in the exact format the team's Streamlit app reads
    SUBS = {"All trips": np.ones(len(te), bool), "Non-airport trips": ~te["pickup_area"].isin(AIRPORTS).to_numpy(),
            "Manhattan only": te["pickup_area"].str.startswith("Manhattan").to_numpy()}
    VAR = f"{M_GB} + RatecodeID"
    app_models = [(M_BASE2, "baseline", p_va_air, p_te_air, 0.5), (M_LR, "model", PV[M_LR], P[M_LR], best_threshold(yva, PV[M_LR])),
                  (M_RF, "model", PV[M_RF], P[M_RF], best_threshold(yva, PV[M_RF])), (M_GB, "model", PV[M_GB], P[M_GB], thr),
                  (VAR, "variant", c_va_r, c_te_r, thr_r)]
    am_rows, curve_rows = [], []
    thin = lambda n: np.unique(np.linspace(0, n - 1, min(300, n)).astype(int))
    for name, kind, pv_, pt_, th_ in app_models:
        for sname, mask in SUBS.items():
            e = evaluate(yte[mask], pt_[mask], th_)
            am_rows.append(dict(model=name, kind=kind, subset=sname, threshold=round(float(th_), 4), precision=e["precision"], recall=e["recall"],
                                f1=e["f1"], pr_auc=e["pr_auc"], roc_auc=e["roc_auc"], tp=e["tp"], fp=e["fp"], fn=e["fn"], tn=e["tn"],
                                n=e["n_test"], positive_rate=e["positive_share"]))
        pr_, rc_, th2 = precision_recall_curve(yte, pt_); th2 = np.append(th2, 1.0); i = thin(len(pr_))
        curve_rows += [dict(model=name, curve="PR", x=round(float(rc_[j]), 4), y=round(float(pr_[j]), 4), threshold=round(float(th2[j]), 4)) for j in i]
        f_, t_, th3 = roc_curve(yte, pt_); i = thin(len(f_)); th3 = np.clip(th3, 0, 1)
        curve_rows += [dict(model=name, curve="ROC", x=round(float(f_[j]), 4), y=round(float(t_[j]), 4), threshold=round(float(th3[j]), 4)) for j in i]
    pd.DataFrame(am_rows).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(OUT / "curves.csv", index=False)

    pred = te.sample(min(a.pred_rows, len(te)), random_state=SEED)
    ix = pred.index.to_numpy()
    out_pred = pd.DataFrame({"pickup_datetime": pred["tpep_pickup_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                             "pickup_date": pred["tpep_pickup_datetime"].dt.strftime("%Y-%m-%d"),
                             "pickup_hour": pred["pickup_hour"], "pickup_dow": pred["pickup_dow"], "is_weekend": pred["is_weekend"],
                             "pickup_area": pred["pickup_area"], "is_airport": pred["pickup_area"].isin(AIRPORTS),
                             "pickup_latitude": pred["pickup_latitude"].round(5), "pickup_longitude": pred["pickup_longitude"].round(5),
                             "passenger_count": pred["passenger_count"], "VendorID": pred["vendorid"].astype(str),
                             "fare_amount": pred["fare_amount"], "high_fare": pred["y"], "pred_best": pred["pred"]})
    for name, kind, pv_, pt_, th_ in app_models:
        out_pred[f"prob__{name}"] = np.round(pt_[ix], 4)
    out_pred["high_fare_probability"] = np.round(P[M_GB][ix], 4)
    out_pred["outcome"] = np.select([(pred["y"] == 1) & (pred["pred"] == 1), (pred["y"] == 0) & (pred["pred"] == 1),
                                     (pred["y"] == 1) & (pred["pred"] == 0)], ["True positive", "False positive", "False negative"], "True negative")
    out_pred["correct"] = (pred["y"] == pred["pred"]).astype(int)
    out_pred.to_csv(OUT / "predictions_test.csv", index=False)

    ah = group_stats(te, ["pickup_area", "pickup_hour"], "p", thr)
    ah.round(4).to_csv(OUT / "area_hour_summary.csv", index=False)
    by_area = group_stats(te, "pickup_area", "p", thr).sort_values("actual_rate", ascending=False)
    by_hour_we = group_stats(te, ["pickup_hour", "is_weekend"], "p", thr)
    by_dow = group_stats(te, "pickup_dow", "p", thr)
    by_area.round(4).to_csv(OUT / "performance_by_area.csv", index=False)

    cent = df.groupby("pickup_area")[["pickup_latitude", "pickup_longitude"]].median().reset_index()
    cent.columns = ["pickup_area", "lat", "lon"]
    cent.round(5).to_csv(OUT / "area_centroids.csv", index=False)

    # extra tables (not read by the app): threshold trade-off and calibration of the final model
    ths = np.linspace(0.02, 0.98, 49)
    tc = []
    for th in ths:
        e = evaluate(yte, c_te, th)
        tc.append({"threshold": round(float(th), 3), "precision": e["precision"], "recall": e["recall"], "f1": e["f1"]})
    pd.DataFrame(tc).to_csv(OUT / "threshold_curve.csv", index=False)
    qb = pd.qcut(pd.Series(c_te), 20, duplicates="drop")
    cal = pd.DataFrame({"p": c_te, "y": yte}).groupby(qb, observed=True).agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size")).reset_index(drop=True)
    cal.round(4).to_csv(OUT / "calibration.csv", index=False)

    if contrib is not None:
        t3 = te.iloc[sh_idx[:3000]]
        shap_df = pd.DataFrame({f"shap_{g}": contrib[:3000, idx].sum(axis=1).round(4) for g, idx in raw_groups.items()})
        vals = {"pickup_area": t3["pickup_area"], "VendorID": t3["vendorid"].astype(str), "pickup_hour": t3["pickup_hour"], "pickup_dow": t3["pickup_dow"],
                "is_weekend": t3["is_weekend"], "year": t3["tpep_pickup_datetime"].dt.year, "passenger_count": t3["passenger_count"],
                "pickup_latitude": t3["pickup_latitude"], "pickup_longitude": t3["pickup_longitude"]}
        for k, v in vals.items():
            shap_df[f"value_{k}"] = v.to_numpy()
        shap_df.to_csv(OUT / "shap_sample.csv", index=False)

    import joblib
    import sklearn
    APP_FEATS = ["pickup_area", "VendorID", "pickup_hour", "pickup_dow", "is_weekend", "year", "passenger_count", "pickup_latitude", "pickup_longitude"]
    model_obj = U.HighFareModel(gb, iso, thr, cols)
    joblib.dump(model_obj, OUT / "model.joblib", compress=3)
    cent = df.iloc[tr_idx].groupby("pickup_area")[["pickup_latitude", "pickup_longitude"]].median()
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M"), sklearn_version=sklearn.__version__, xgboost_version=xgb.__version__ if HAVE_XGB else None,
                input_file=str(path), rows_used=int(n_all), train_rows=int(len(tr_idx)), val_rows=int(len(va_idx)), test_rows=int(len(te_idx)),
                split=("train: Jan 2015, Jan-Feb 2016 · test: Mar 2016" if a.split == "time" else split_desc),
                high_fare_cutoff=round(fare_thr, 2), high_fare_percentile=HIGH_FARE_QUANTILE, features=APP_FEATS, best_model=M_GB,
                thresholds={n: round(float(t_), 4) for n, _, _, _, t_ in app_models},
                validation_pr_auc={n: round(float(average_precision_score(yva, pv_)), 4) for n, _, pv_, _, _ in app_models},
                area_centroids={ar: [float(r.pickup_latitude), float(r.pickup_longitude)] for ar, r in cent.iterrows()},
                vendors=sorted(df["vendorid"].astype(str).unique().tolist()), shap=contrib is not None, has_ratecode=True,
                probabilities="calibrated (isotonic regression fitted on the validation set)")
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2))

    # ---------------------------------------------------------------- summary json + printed results
    prim = metrics[(metrics.experiment == "model_comparison")].set_index("model")
    ab = metrics[metrics.experiment == "ratecode_ablation"]
    summary = {
        "run_label": a.dev_label or "final", "data_file": path.name, "split": split_desc, "device": device,
        "rows_total": n_all, "rows_train": int(len(tr_idx)), "rows_val": int(len(va_idx)), "rows_test": int(len(te_idx)),
        "high_fare_threshold_usd": round(fare_thr, 2), "positive_share": round(float(y_all.mean()), 4),
        "decision_threshold": round(float(thr), 4), "features": cols, "feature_groups": list(groups),
        "final_model": M_GB, "model_metrics": {m: prim.loc[m].drop(["experiment", "run_label"]).to_dict() for m in prim.index},
        "ratecode_ablation": ab[["feature_set", "subset", "f1", "recall", "precision", "pr_auc"]].to_dict("records"),
        "imbalance": metrics[metrics.experiment == "imbalance_handling"][["model", "f1", "recall", "precision", "pr_auc"]].to_dict("records"),
        "top_features": imp["feature_group"].head(5).tolist(), "importance": imp[["feature_group", "shap_share_pct", "perm_pr_auc_drop"]].to_dict("records"),
        "by_area": by_area[["pickup_area", "trips", "actual_rate", "predicted_rate", "precision", "recall", "f1"]].round(4).to_dict("records"),
        "have_shap": contrib is not None, "runtime_sec": round(time.time() - T0, 1),
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = [f"RESULTS  (test = {len(te_idx):,} trips, {split_desc})", f"High-fare = fare > ${fare_thr:.2f}  |  positives {y_all.mean():.1%}  |  features known at pickup only", ""]
    lines.append(f"{'Model':<26}{'F1':>7}{'Recall':>8}{'Precision':>11}{'PR-AUC':>8}{'ROC-AUC':>9}")
    for m in [M_BASE0, M_BASE1, M_LR, M_RF, M_GB]:
        r = prim.loc[m]
        lines.append(f"{m:<26}{r.f1:>7.3f}{r.recall:>8.3f}{r.precision:>11.3f}{r.pr_auc:>8.3f}{r.roc_auc:>9.3f}")
    lines.append("")
    for _, r in ab.iterrows():
        if r.model == M_GB:
            lines.append(f"{M_GB} {r.feature_set:<20} on {r['subset']:<26} F1 {r.f1:.3f} | recall {r.recall:.3f} | PR-AUC {r.pr_auc:.3f}")
    lines.append("")
    lines.append("Top features (SHAP share): " + ", ".join(f"{g} {s:.0f}%" for g, s in zip(imp.feature_group.head(5), imp.shap_share_pct.head(5))) if contrib is not None
                 else "Top features (permutation): " + ", ".join(imp.feature_group.head(5)))
    block = "\n".join(lines)
    (OUT / "results_for_chat.txt").write_text(block + "\n")
    print("\n" + "=" * 90 + "\n" + block + "\n" + "=" * 90 + "\n", flush=True)

    # ============================================================================================
    # 5. Figures (data and model are already saved above, so a plotting problem cannot lose them)
    # ============================================================================================
    log("Drawing figures ...")
    failed = []

    def fig_(name):
        def deco(fn):
            try:
                fn(); plt.close("all"); log(f"  {name}")
            except Exception:
                failed.append(name); plt.close("all"); log(f"  FAILED {name}\n{traceback.format_exc()}")
            return fn
        return deco

    def save(fig, name):
        fig.tight_layout(); fig.savefig(FIG / name, dpi=200, facecolor="white"); plt.close(fig)

    models_order = [M_BASE0, M_BASE1, M_LR, M_RF, M_GB]
    prev = float(yte.mean())

    @fig_("ml_01_model_comparison")
    def _():
        fig, ax = plt.subplots(figsize=(11, 5))
        metr = [("f1", "F1"), ("recall", "Recall"), ("precision", "Precision"), ("pr_auc", "PR-AUC")]
        w = 0.18
        for i, (k, lab) in enumerate(metr):
            vals = [prim.loc[m, k] for m in models_order]
            b = ax.bar(np.arange(len(models_order)) + (i - 1.5) * w, vals, w, label=lab, color=[BLUE, ORANGE, TEAL, GOLD][i])
            for r, v in zip(b, vals):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(np.arange(len(models_order))); ax.set_xticklabels([m.replace(" (", "\n(") for m in models_order])
        ax.set_ylim(0, 1.05); ax.legend(ncol=4, loc="upper left", frameon=False)
        ax.set_title(f"Model comparison on the held-out test set ({len(te_idx):,} trips)")
        ax.set_ylabel("Score (higher is better)"); save(fig, "ml_01_model_comparison.png")

    @fig_("ml_02_pr_curves")
    def _():
        fig, ax = plt.subplots(figsize=(7.5, 6))
        for m in [M_BASE1, M_LR, M_RF, M_GB]:
            pr, rc, _ = precision_recall_curve(yte, P[m])
            ax.plot(rc, pr, color=MODEL_COLORS[m], lw=2.6 if m == M_GB else 1.8, label=f"{m} (PR-AUC {prim.loc[m, 'pr_auc']:.2f})")
        ax.axhline(prev, color=GREY, ls="--", lw=1.2, label=f"Chance = share of high-fare trips ({prev:.0%})")
        ax.plot(r_final["recall"], r_final["precision"], "o", color=RED, ms=9, zorder=5, label=f"Chosen operating point (threshold {thr:.2f})")
        ax.set_xlabel("Recall (share of high-fare trips caught)"); ax.set_ylabel("Precision (share of flags that are right)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(loc="upper right", fontsize=8.5, frameon=False)
        ax.set_title("Precision-recall: how much better than chance?"); save(fig, "ml_02_pr_curves.png")

    @fig_("ml_03_confusion_matrix")
    def _():
        r = r_final; cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
        for ax, norm, ttl in [(axs[0], False, "Number of trips"), (axs[1], True, "Share of each true class")]:
            M = cm / cm.sum(axis=1, keepdims=True) if norm else cm
            ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{M[i, j]:.0%}" if norm else f"{M[i, j]:,}", ha="center", va="center", fontsize=14,
                            color="white" if (cm / cm.sum(axis=1, keepdims=True))[i, j] > 0.5 else "#1B2230")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted\nnot high-fare", "Predicted\nhigh-fare"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Actually\nnot high-fare", "Actually\nhigh-fare"]); ax.set_title(ttl)
            for s in ax.spines.values(): s.set_visible(False)
        fig.suptitle(f"{M_GB}: confusion matrix at threshold {thr:.2f}", fontweight="bold"); save(fig, "ml_03_confusion_matrix.png")

    @fig_("ml_04_threshold_tradeoff")
    def _():
        t_ = pd.read_csv(OUT / "threshold_curve.csv")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(t_.threshold, t_.precision, color=BLUE, lw=2, label="Precision"); ax.plot(t_.threshold, t_.recall, color=ORANGE, lw=2, label="Recall")
        ax.plot(t_.threshold, t_.f1, color=TEAL, lw=2.8, label="F1")
        ax.axvline(thr, color=RED, ls="--"); ax.text(thr + 0.01, 0.05, f"chosen threshold {thr:.2f}\n(best F1 on validation)", color=RED, fontsize=9)
        ax.set_xlabel("Probability threshold for flagging a trip as high-fare"); ax.set_ylabel("Score"); ax.set_ylim(0, 1.02)
        ax.legend(frameon=False); ax.set_title("Threshold trade-off: catch more vs be right more"); save(fig, "ml_04_threshold_tradeoff.png")

    @fig_("ml_05_feature_importance")
    def _():
        d = imp.iloc[::-1]
        fig, axs = plt.subplots(1, 2 if contrib is not None else 1, figsize=(12 if contrib is not None else 6.5, 5), squeeze=False)
        axs = axs[0]; k = 0
        if contrib is not None:
            axs[0].barh(d.feature_group, d.shap_share_pct, color=TEAL)
            for y_, v in enumerate(d.shap_share_pct): axs[0].text(v + 0.5, y_, f"{v:.0f}%", va="center", fontsize=9)
            axs[0].set_xlabel("Share of total SHAP impact (%)"); axs[0].set_title("SHAP: what drives the predictions"); k = 1
        axs[k].barh(d.feature_group, d.perm_pr_auc_drop, xerr=d.perm_std, color=ORANGE)
        axs[k].set_xlabel("Drop in PR-AUC when the feature is shuffled"); axs[k].set_title("Permutation importance")
        save(fig, "ml_05_feature_importance.png")

    @fig_("ml_06_shap_beeswarm")
    def _():
        if contrib is None: raise RuntimeError("SHAP needs xgboost")
        top = np.argsort(-np.abs(contrib[:, :-1]).mean(axis=0))[:12][::-1]
        sm = rng.choice(n_sh, min(3000, n_sh), replace=False)
        fig, ax = plt.subplots(figsize=(9.5, 6))
        for row, j in enumerate(top):
            v = Xsh.iloc[sm, j].to_numpy(); lo, hi = np.percentile(v, [5, 95])
            c = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1) if hi > lo else (v > 0).astype(float)
            ax.scatter(contrib[sm, j], row + rng.uniform(-0.28, 0.28, len(sm)), c=c, cmap="coolwarm", s=5, alpha=0.6, linewidths=0)
        ax.axvline(0, color=GREY, lw=1); ax.set_yticks(range(len(top))); ax.set_yticklabels([cols[j] for j in top])
        ax.set_xlabel("SHAP value (log-odds): pushes towards high-fare (right) or not (left)")
        sm_ = plt.cm.ScalarMappable(cmap="coolwarm"); cb = fig.colorbar(sm_, ax=ax, pad=0.01, ticks=[0, 1]); cb.ax.set_yticklabels(["low", "high"]); cb.set_label("Feature value")
        ax.set_title("How each feature moves the prediction (3,000 test trips)"); save(fig, "ml_06_shap_beeswarm.png")

    @fig_("ml_07_actual_vs_predicted_by_hour")
    def _():
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for ax, we, ttl in [(axs[0], 0, "Weekdays"), (axs[1], 1, "Weekends")]:
            d = by_hour_we[by_hour_we.is_weekend == we].sort_values("pickup_hour")
            ax.plot(d.pickup_hour, d.actual_rate * 100, color=BLUE, lw=2.4, marker="o", ms=4, label="Actual share of high-fare trips")
            ax.plot(d.pickup_hour, d.predicted_rate * 100, color=ORANGE, lw=2.4, ls="--", marker="s", ms=4, label="Model's average probability")
            ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Pickup hour"); ax.set_title(ttl)
        axs[0].set_ylabel("% high-fare"); axs[0].legend(frameon=False, fontsize=9)
        fig.suptitle("Does the model follow the time-of-day pattern? (test month)", fontweight="bold"); save(fig, "ml_07_actual_vs_predicted_by_hour.png")

    @fig_("ml_08_performance_by_area")
    def _():
        d = by_area.sort_values("actual_rate")
        fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]}, sharey=True)
        yy = np.arange(len(d))
        axs[0].barh(yy + 0.2, d.actual_rate * 100, 0.4, color=BLUE, label="Actual"); axs[0].barh(yy - 0.2, d.predicted_rate * 100, 0.4, color=ORANGE, label="Predicted (avg probability)")
        axs[0].set_yticks(yy); axs[0].set_yticklabels(d.pickup_area); axs[0].set_xlabel("% high-fare"); axs[0].legend(frameon=False, loc="lower right")
        axs[0].set_title("High-fare share by pickup area")
        axs[1].scatter(d.recall * 100, yy, color=TEAL, s=70, label="Recall", zorder=3); axs[1].scatter(d.precision * 100, yy, color=RED, s=70, marker="D", label="Precision", zorder=3)
        for y_, a_, b_ in zip(yy, d.recall * 100, d.precision * 100): axs[1].plot([a_, b_], [y_, y_], color=GREY, lw=1.2, zorder=1)
        axs[1].set_xlim(0, 105); axs[1].set_xlabel("% (at the chosen threshold)"); axs[1].legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14)); axs[1].set_title("Where it works and where it struggles")
        save(fig, "ml_08_performance_by_area.png")

    @fig_("ml_09_calibration")
    def _():
        fig, ax = plt.subplots(figsize=(6.2, 6))
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="Perfect calibration"); ax.plot(cal.mean_predicted, cal.observed_rate, color=TEAL, lw=2.4, marker="o", label=M_GB)
        ax.set_xlabel("Predicted probability"); ax.set_ylabel("Actual share of high-fare trips"); ax.legend(frameon=False)
        ax.set_title("Calibration: can the probability be trusted?"); save(fig, "ml_09_calibration.png")

    @fig_("ml_10_ratecode_and_imbalance")
    def _():
        fig, axs = plt.subplots(1, 2, figsize=(13, 5))
        d = ab[ab.model == M_GB]
        lab = ["All test trips", "Standard-rate trips only"]; x = np.arange(2); w = 0.34
        for i, (fs, col) in enumerate([("pickup only", TEAL), ("pickup + rate code", RED)]):
            v = [d[(d.feature_set == fs) & (d["subset"] == s)].f1.iloc[0] for s in ["all test trips", "standard-rate trips only"]]
            b = axs[0].bar(x + (i - 0.5) * w, v, w, color=col, label=fs)
            for r, vv in zip(b, v): axs[0].text(r.get_x() + r.get_width() / 2, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=9)
        axs[0].set_xticks(x); axs[0].set_xticklabels(lab); axs[0].set_ylabel("F1"); axs[0].set_ylim(0, 1); axs[0].legend(frameon=False)
        axs[0].set_title("Effect of adding the rate code")
        im = metrics[metrics.experiment == "imbalance_handling"]
        x = np.arange(len(im)); axs[1].bar(x - 0.2, im.f1, 0.4, color=TEAL, label="F1"); axs[1].bar(x + 0.2, im.pr_auc, 0.4, color=GOLD, label="PR-AUC")
        for xi, f_, p_ in zip(x, im.f1, im.pr_auc):
            axs[1].text(xi - 0.2, f_ + 0.01, f"{f_:.2f}", ha="center", fontsize=8.5); axs[1].text(xi + 0.2, p_ + 0.01, f"{p_:.2f}", ha="center", fontsize=8.5)
        axs[1].set_xticks(x); axs[1].set_xticklabels(im.model, fontsize=9); axs[1].set_ylim(0, 1); axs[1].legend(frameon=False)
        axs[1].set_title(f"Handling the imbalance (same {len(sub):,} training trips)")
        save(fig, "ml_10_ratecode_and_imbalance.png")

    @fig_("ml_11_probability_map")
    def _():
        d = te.sample(min(600_000, len(te)), random_state=SEED)
        fig, ax = plt.subplots(figsize=(6.6, 7.4))
        hb = ax.hexbin(d.pickup_longitude, d.pickup_latitude, C=d.p, reduce_C_function=np.mean, gridsize=90, extent=(-74.05, -73.75, 40.58, 40.92),
                       mincnt=max(5, len(d) // 20000), cmap="YlOrRd", vmin=0, vmax=0.8)
        fig.colorbar(hb, ax=ax, label="Average predicted probability of a high fare", shrink=0.8)
        ax.set_aspect(1 / np.cos(np.radians(40.75))); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_title("Where the model expects expensive trips"); save(fig, "ml_11_probability_map.png")

    @fig_("ml_12_local_explanations")
    def _():
        if gs is None: raise RuntimeError("SHAP needs xgboost")
        base = contrib[:, -1].mean()
        pp, yy_, aa = c_te[sh_idx], yte[sh_idx], te["pickup_area"].to_numpy()[sh_idx]
        picks = []
        tp_ = np.where((yy_ == 1) & (pp >= thr))[0]; picks.append((tp_[np.argmax(pp[tp_])], "Correctly flagged: highest-confidence trip"))
        mid = np.where(aa == "Manhattan: 14th to 59th St")[0]; picks.append((mid[np.argsort(pp[mid])[len(mid) // 2]], "Typical Midtown trip"))
        fn_ = np.where((yy_ == 1) & (pp < thr))[0]
        if len(fn_): picks.append((fn_[np.argmax(pp[fn_])], "Missed: high-fare trip the model almost caught"))
        fig, axs = plt.subplots(1, len(picks), figsize=(5.2 * len(picks), 5), sharex=True)
        axs = np.atleast_1d(axs)
        for ax, (i, ttl) in zip(axs, picks):
            vals = pd.Series({g: gs[g][i] for g in gs}).sort_values(key=np.abs).tail(7)
            ax.barh(vals.index, vals.values, color=[RED if v > 0 else BLUE for v in vals.values]); ax.axvline(0, color=GREY, lw=1)
            r0 = te.iloc[sh_idx[i]]
            ax.set_title(f"{ttl}\n{aa[i]}, {int(r0.pickup_hour):02d}:00, p={pp[i]:.0%}, actual {'high' if yy_[i] else 'not high'}", fontsize=10)
            ax.set_xlabel("SHAP (log-odds)")
        fig.suptitle("Why did the model say that? Red pushes towards high-fare, blue away", fontweight="bold"); save(fig, "ml_12_local_explanations.png")

    summary["figures_failed"] = failed
    summary["runtime_sec"] = round(time.time() - T0, 1)
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # ---------------------------------------------------------------- markdown summary for the report
    md = [f"# ML results (auto-generated by train_model.py){' - ' + a.dev_label if a.dev_label else ''}", "",
          f"- Data: `{path.name}`, {n_all:,} clean trips. Target: fare > ${fare_thr:.2f} (80th percentile), {y_all.mean():.1%} positive.",
          f"- Split: {split_desc}. Train {len(tr_idx):,} / validation {len(va_idx):,} / test {len(te_idx):,}.",
          f"- Decision threshold {thr:.3f} (best F1 on validation). Probabilities calibrated with isotonic regression.",
          f"- Device: {device}. Total runtime {summary['runtime_sec']/60:.1f} min.", "", "```", block, "```", "",
          "## Files", "- `app/model_outputs/`: metadata.json, model.joblib, metrics.csv, curves.csv, importance.csv, predictions_test.csv, shap_sample.csv (read by the Streamlit app); "
          "metrics_detailed.csv, importance_groups.csv, performance_by_area.csv, area_hour_summary.csv, threshold_curve.csv, calibration.csv, run_summary.json (extra)",
          "- `figures/ml_01..ml_12_*.png`"]
    Path(a.md).write_text("\n".join(md) + "\n")
    log(f"Done in {summary['runtime_sec'] / 60:.1f} min. Outputs: {OUT}" + (f" | FIGURES FAILED: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
