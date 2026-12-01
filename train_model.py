"""
train_model.py  -  DATA-230 Group 9, NYC Yellow Taxi
Trains the "will this trip be high-fare?" classifier using only what is known at
pickup, and exports every file the Streamlit app (and the Power BI dashboard) reads.

Run (Colab or laptop), from the repo root:
    python train_model.py --input data/processed/yellow_taxi_clean_1.parquet

Outputs go to app/model_outputs/:
    metadata.json          settings, cut-off, thresholds, area centroids
    model.joblib           best model (sklearn Pipeline, takes raw columns)
    metrics.csv            precision / recall / F1 / PR-AUC / ROC-AUC per model and subset
    curves.csv             precision-recall and ROC curve points per model
    importance.csv         permutation importance of each input (best model)
    shap_sample.csv        SHAP values for 3,000 test trips (only if `shap` is installed)
    predictions_test.csv   up to 200,000 March-2016 test trips with each model's probability

Leakage rule: only pickup-time information is used. trip_distance, duration, speed,
dropoff_*, tip, total, extra, mta_tax and tolls are never inputs.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from matplotlib.path import Path as PolyPath
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SEED = 42
HIGH_FARE_PERCENTILE = 0.80

# ----------------------------------------------------------------------------
# 1. Pickup areas from GPS (same 9 groups as the Tableau dashboard).
#    If your data already has a `pickup_area` column it is used as is.
#    Polygons are coarse (lon, lat) outlines, good enough for area-level analysis.
# ----------------------------------------------------------------------------
MANHATTAN = PolyPath([
    (-74.019, 40.700), (-73.997, 40.708), (-73.972, 40.711), (-73.973, 40.727),
    (-73.971, 40.744), (-73.959, 40.758), (-73.943, 40.775), (-73.928, 40.795),
    (-73.929, 40.808), (-73.934, 40.835), (-73.922, 40.856), (-73.910, 40.873),
    (-73.927, 40.878), (-73.947, 40.850), (-73.962, 40.824), (-73.990, 40.773),
    (-74.010, 40.752), (-74.014, 40.725), (-74.019, 40.700)])
BROOKLYN = PolyPath([
    (-74.042, 40.570), (-74.035, 40.640), (-74.020, 40.680), (-74.010, 40.700),
    (-73.990, 40.705), (-73.970, 40.710), (-73.962, 40.739), (-73.920, 40.710),
    (-73.870, 40.690), (-73.855, 40.640), (-73.860, 40.570), (-74.042, 40.570)])
JFK = (40.620, 40.670, -73.830, -73.745)        # lat_min, lat_max, lon_min, lon_max
LGA = (40.763, 40.781, -73.890, -73.855)

# Manhattan bands: distance along the avenue axis (29 degrees east of north)
_AXIS = np.deg2rad(29.0)
_ORIGIN = (40.7359, -73.9911)                   # 14th St & 5th Ave
_ST59 = (40.7644, -73.9730)                     # 59th St & 5th Ave


def _along_axis(lat, lon):
    north = (lat - _ORIGIN[0]) * 111.0
    east = (lon - _ORIGIN[1]) * 111.0 * np.cos(np.deg2rad(40.75))
    return north * np.cos(_AXIS) + east * np.sin(_AXIS)


_D59 = _along_axis(np.array(_ST59[0]), np.array(_ST59[1]))


def assign_pickup_area(lat, lon):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    pts = np.column_stack([lon, lat])
    area = np.full(len(lat), "Queens", dtype=object)
    area[(lat > 40.785) & (lon > -73.935) & (lon < -73.765)] = "Bronx"
    area[BROOKLYN.contains_points(pts)] = "Brooklyn"
    area[(lon < -74.03) | (lat < 40.57) | ((lon < -74.05) & (lat < 40.65))] = \
        "Other (Staten Is., NJ, edges)"
    man = MANHATTAN.contains_points(pts)
    d = _along_axis(lat, lon)
    area[man & (d < 0)] = "Manhattan: below 14th St"
    area[man & (d >= 0) & (d < _D59)] = "Manhattan: 14th to 59th St"
    area[man & (d >= _D59)] = "Manhattan: above 59th St"
    area[(lat >= JFK[0]) & (lat <= JFK[1]) & (lon >= JFK[2]) & (lon <= JFK[3])] = "JFK Airport"
    area[(lat >= LGA[0]) & (lat <= LGA[1]) & (lon >= LGA[2]) & (lon <= LGA[3])] = "LaGuardia Airport"
    return area


# ----------------------------------------------------------------------------
# 2. Load only the columns we need (column names matched ignoring case,
#    because 2015 says RateCodeID and 2016 says RatecodeID)
# ----------------------------------------------------------------------------
WANTED = {
    "tpep_pickup_datetime": "pickup_datetime",
    "pickup_latitude": "pickup_latitude",
    "pickup_longitude": "pickup_longitude",
    "passenger_count": "passenger_count",
    "vendorid": "VendorID",
    "ratecodeid": "RatecodeID",
    "fare_amount": "fare_amount",
    "pickup_area": "pickup_area",
}


def load(path, max_rows):
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        cols = pq.read_schema(path).names
    else:
        cols = pd.read_csv(path, nrows=0).columns.tolist()
    keep = {c: WANTED[c.lower()] for c in cols if c.lower() in WANTED}
    missing = {"pickup_datetime", "pickup_latitude", "pickup_longitude", "fare_amount"} - set(keep.values())
    if missing:
        raise SystemExit(f"Input is missing required columns: {missing}")
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, columns=list(keep))
    else:
        df = pd.read_csv(path, usecols=list(keep))
    df = df.rename(columns=keep)
    print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")
    if max_rows and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=SEED)
        print(f"Random sample of {len(df):,} rows used for modelling")
    return df.reset_index(drop=True)


def add_features(df):
    ts = pd.to_datetime(df["pickup_datetime"])
    df["pickup_hour"] = ts.dt.hour
    df["pickup_dow"] = ts.dt.dayofweek               # 0 = Monday
    df["is_weekend"] = (df["pickup_dow"] >= 5).astype(int)
    df["year"] = ts.dt.year
    df["month"] = ts.dt.month
    if "pickup_area" not in df.columns:
        df["pickup_area"] = assign_pickup_area(df["pickup_latitude"], df["pickup_longitude"])
    df["pickup_area"] = df["pickup_area"].astype(str)
    df["passenger_count"] = df.get("passenger_count", 1)
    df["VendorID"] = df.get("VendorID", 1)
    df["VendorID"] = df["VendorID"].astype(str)
    if "RatecodeID" in df.columns:
        df["RatecodeID"] = df["RatecodeID"].astype("Int64").astype(str)
    df["is_airport"] = df["pickup_area"].str.contains("Airport")
    return df


# Inputs known at pickup. Month is left out on purpose: the test month (March)
# never appears in training, so the time split checks that the model works on
# a month it has not seen.
CAT = ["pickup_area", "VendorID"]
NUM = ["pickup_hour", "pickup_dow", "is_weekend", "year", "passenger_count",
       "pickup_latitude", "pickup_longitude"]


def make_models(cat, num):
    lr_pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat + ["pickup_hour", "pickup_dow"]),
        ("num", StandardScaler(), [c for c in num if c not in ("pickup_hour", "pickup_dow")]),
    ])
    tree_pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        ("num", "passthrough", num),
    ], verbose_feature_names_out=False)
    is_cat = [True] * len(cat) + [False] * len(num)
    return {
        "Logistic regression": Pipeline([
            ("pre", lr_pre),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=500))]),
        "Random forest": Pipeline([
            ("pre", tree_pre),
            ("clf", RandomForestClassifier(
                n_estimators=150, max_depth=14, min_samples_leaf=20, max_samples=0.5,
                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED))]),
        "Gradient boosting": Pipeline([
            ("pre", tree_pre),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                categorical_features=is_cat, class_weight="balanced",
                early_stopping=True, random_state=SEED))]),
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def scores(y, p, thr):
    pred = (p >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) > 1
    return dict(precision=prec, recall=rec, f1=f1,
                pr_auc=average_precision_score(y, p) if both else np.nan,
                roc_auc=roc_auc_score(y, p) if both else np.nan,
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), n=int(len(y)),
                positive_rate=float(np.mean(y)))


def subsets(test):
    return {"All trips": np.ones(len(test), bool),
            "Non-airport trips": ~test["is_airport"].to_numpy(),
            "Manhattan only": test["pickup_area"].str.startswith("Manhattan").to_numpy()}


def thin(x, y, extra, n=300):
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).astype(int))
    return x[idx], y[idx], extra[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="clean parquet or csv")
    ap.add_argument("--out", default="app/model_outputs")
    ap.add_argument("--max-rows", type=int, default=2_000_000, help="rows sampled from the input")
    ap.add_argument("--train-rows", type=int, default=1_000_000)
    ap.add_argument("--pred-rows", type=int, default=200_000, help="test rows written for the dashboards")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = add_features(load(args.input, args.max_rows))

    # ---- time split: test = March 2016 (falls back to a random 20% if absent)
    is_test = ((df["year"] == 2016) & (df["month"] == 3)).to_numpy()
    if is_test.sum() < 1000:
        print("WARNING: no March 2016 rows found, using a random 20% test split instead")
        is_test = np.random.default_rng(SEED).random(len(df)) < 0.2
        split_note = "random 20% test split (no March 2016 rows in input)"
    else:
        split_note = "train: Jan 2015, Jan-Feb 2016 · test: Mar 2016"
    train_all, test = df[~is_test], df[is_test].reset_index(drop=True)

    # ---- target: 80th percentile of fare, computed on training data only
    cutoff = float(train_all["fare_amount"].quantile(HIGH_FARE_PERCENTILE))
    df["high_fare"] = (df["fare_amount"] > cutoff).astype(int)
    train_all = df[~is_test]
    test = df[is_test].reset_index(drop=True)
    print(f"High-fare cut-off (80th percentile of training fares): ${cutoff:.2f}")
    print(f"Train rows {len(train_all):,} · test rows {len(test):,} · "
          f"high-fare share train {train_all.high_fare.mean():.1%}, test {test.high_fare.mean():.1%}")

    if len(train_all) > args.train_rows:
        train_all = train_all.sample(n=args.train_rows, random_state=SEED)
    train, val = train_test_split(train_all, test_size=0.15, random_state=SEED,
                                  stratify=train_all["high_fare"])
    feats = CAT + NUM
    y_tr, y_va, y_te = train.high_fare.to_numpy(), val.high_fare.to_numpy(), test.high_fare.to_numpy()

    metrics, curves, probs, thresholds, fitted, val_prauc = [], [], {}, {}, {}, {}

    def evaluate(name, p_val, p_test, kind):
        thr = best_f1_threshold(y_va, p_val) if kind == "model" else 0.5
        thresholds[name] = thr
        probs[name] = p_test
        val_prauc[name] = average_precision_score(y_va, p_val)
        for sname, mask in subsets(test).items():
            if mask.sum() == 0:
                continue
            row = scores(y_te[mask], p_test[mask], thr)
            metrics.append(dict(model=name, kind=kind, subset=sname, threshold=thr, **row))
        pr, rc, th = precision_recall_curve(y_te, p_test)
        rc_, pr_, th_ = thin(rc, pr, np.append(th, 1.0))
        curves.extend([dict(model=name, curve="PR", x=a, y=b, threshold=c) for a, b, c in zip(rc_, pr_, th_)])
        fpr, tpr, th2 = roc_curve(y_te, p_test)
        f_, t_, th2_ = thin(fpr, tpr, np.clip(th2, 0, 1))
        curves.extend([dict(model=name, curve="ROC", x=a, y=b, threshold=c) for a, b, c in zip(f_, t_, th2_)])
        m = [r for r in metrics if r["model"] == name and r["subset"] == "All trips"][0]
        print(f"  {name:<34} F1 {m['f1']:.3f}  recall {m['recall']:.3f}  "
              f"PR-AUC {m['pr_auc']:.3f}  ({time.time() - t0:.0f}s)")

    # ---- baseline: the "airport rule" a human would guess
    print("Training models ...")
    evaluate("Baseline: airport pickup = high-fare",
             val["is_airport"].astype(float).to_numpy(),
             test["is_airport"].astype(float).to_numpy(), "baseline")

    for name, pipe in make_models(CAT, NUM).items():
        pipe.fit(train[feats], y_tr)
        fitted[name] = pipe
        evaluate(name, pipe.predict_proba(val[feats])[:, 1], pipe.predict_proba(test[feats])[:, 1], "model")

    best = max(fitted, key=lambda n: val_prauc[n])        # chosen on validation, not test
    print(f"Best model (validation PR-AUC): {best}")

    # ---- does adding RatecodeID change things? (rate code 2 = JFK flat fare)
    if "RatecodeID" in df.columns:
        pipe = make_models(CAT + ["RatecodeID"], NUM)[best]
        pipe.fit(train[feats + ["RatecodeID"]], y_tr)
        evaluate(f"{best} + RatecodeID",
                 pipe.predict_proba(val[feats + ["RatecodeID"]])[:, 1],
                 pipe.predict_proba(test[feats + ["RatecodeID"]])[:, 1], "variant")

    # ---- permutation importance of each raw input (best model)
    print("Permutation importance ...")
    imp_rows = test.sample(n=min(30_000, len(test)), random_state=SEED)
    pi = permutation_importance(fitted[best], imp_rows[feats], imp_rows["high_fare"],
                                scoring="average_precision", n_repeats=5,
                                random_state=SEED, n_jobs=-1)
    pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False).to_csv(out / "importance.csv", index=False)

    # ---- SHAP for tree models (optional: pip install shap)
    shap_ok = False
    if best != "Logistic regression":
        try:
            import shap
            rows = test.sample(n=min(3_000, len(test)), random_state=SEED)
            pre, clf = fitted[best].named_steps["pre"], fitted[best].named_steps["clf"]
            X = pd.DataFrame(pre.transform(rows[feats]), columns=pre.get_feature_names_out())
            sv = shap.TreeExplainer(clf).shap_values(X)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if np.ndim(sv) == 3 else sv)
            shap_df = pd.DataFrame(sv, columns=[f"shap_{c}" for c in X.columns])
            for c in feats:
                shap_df[f"value_{c}"] = rows[c].to_numpy()
            shap_df.to_csv(out / "shap_sample.csv", index=False)
            shap_ok = True
            print("SHAP values saved")
        except Exception as e:   # noqa: BLE001
            print(f"SHAP skipped ({type(e).__name__}: {e}). `pip install shap` to add it.")

    # ---- predictions file for the dashboards
    pred = test.copy()
    for name, p in probs.items():
        pred[f"prob__{name}"] = np.round(p, 4)
    pred["pred_best"] = (probs[best] >= thresholds[best]).astype(int)
    if len(pred) > args.pred_rows:
        pred = pred.sample(n=args.pred_rows, random_state=SEED)
    keep = ["pickup_datetime", "pickup_hour", "pickup_dow", "is_weekend", "pickup_area", "is_airport",
            "pickup_latitude", "pickup_longitude", "passenger_count", "VendorID", "fare_amount",
            "high_fare", "pred_best"] + [c for c in pred.columns if c.startswith("prob__")]
    pred[keep].to_csv(out / "predictions_test.csv", index=False)

    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    joblib.dump(fitted[best], out / "model.joblib", compress=3)
    mb = (out / "model.joblib").stat().st_size / 1e6
    print(f"model.joblib is {mb:.1f} MB" + ("  WARNING: over GitHub's 100 MB limit; lower "
          "max_depth / n_estimators of the random forest or use Git LFS" if mb > 95 else ""))

    cent = train_all.groupby("pickup_area")[["pickup_latitude", "pickup_longitude"]].median()
    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M"), sklearn_version=sklearn.__version__,
        input_file=str(args.input), rows_used=int(len(df)), train_rows=int(len(train)),
        val_rows=int(len(val)), test_rows=int(len(test)), split=split_note,
        high_fare_cutoff=round(cutoff, 2), high_fare_percentile=HIGH_FARE_PERCENTILE,
        features=feats, best_model=best, thresholds=thresholds,
        validation_pr_auc={k: round(v, 4) for k, v in val_prauc.items()},
        area_centroids={a: [float(r.pickup_latitude), float(r.pickup_longitude)] for a, r in cent.iterrows()},
        vendors=sorted(df["VendorID"].unique().tolist()), shap=shap_ok,
        has_ratecode=bool("RatecodeID" in df.columns),
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Done in {time.time() - t0:.0f}s. Files written to {out.resolve()}")


if __name__ == "__main__":
    main()
