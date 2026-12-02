"""Shared helpers for the high-fare model.

Used by BOTH train_model.py (training) and the Streamlit app (serving), so the features are
built in exactly one place and the app cannot drift away from what the model was trained on.

Typical use in Streamlit:

    from taxi_model_utils import load_bundle, predict_trips, explain_trips, assign_area
    model = load_bundle("app/model_outputs/model.joblib")
    trips = pd.DataFrame([{"pickup_hour": 17, "pickup_dow": 4, "year": 2016, "passenger_count": 1,
                           "VendorID": "2", "pickup_latitude": 40.7580, "pickup_longitude": -73.9855}])
    trips["pickup_area"] = assign_area(trips["pickup_latitude"], trips["pickup_longitude"])
    out = predict_trips(model, trips)          # adds high_fare_probability and high_fare_flag
    why = explain_trips(model, trips)          # per-feature-group contribution (log-odds)
"""
import re
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

# ----------------------------------------------------------------------------------------------
# Pickup areas (same rules as notebooks/03_eda_part2.ipynb, so numbers match the EDA)
# ----------------------------------------------------------------------------------------------
AREAS = ["JFK Airport", "LaGuardia Airport", "Manhattan: below 14th St", "Manhattan: 14th to 59th St",
         "Manhattan: above 59th St", "Bronx", "Brooklyn", "Queens", "Other (Staten Is., NJ, edges)"]

_MANHATTAN = MplPath([
    (-73.927, 40.878), (-73.948, 40.850), (-73.962, 40.820), (-73.977, 40.800), (-73.988, 40.782),
    (-73.995, 40.772), (-74.008, 40.755), (-74.011, 40.741), (-74.017, 40.712), (-74.020, 40.700),
    (-74.010, 40.701), (-73.998, 40.707), (-73.975, 40.711), (-73.971, 40.727), (-73.971, 40.745),
    (-73.959, 40.759), (-73.943, 40.775), (-73.930, 40.795), (-73.934, 40.812), (-73.930, 40.835),
    (-73.910, 40.872), (-73.927, 40.878)])


def assign_area(lat, lon):
    """Approximate pickup area from GPS (no official zone IDs exist in the raw data)."""
    lat = np.asarray(lat, dtype="float64")
    lon = np.asarray(lon, dtype="float64")

    def box(a, b, c, d):
        return (lat >= a) & (lat <= b) & (lon >= c) & (lon <= d)

    in_man = np.zeros(len(lat), dtype=bool)
    cand = box(40.698, 40.880, -74.021, -73.907)
    if cand.any():
        in_man[cand] = _MANHATTAN.contains_points(np.column_stack([lon[cand], lat[cand]]))
    conditions = [
        box(40.620, 40.665, -73.835, -73.745),
        box(40.763, 40.783, -73.890, -73.855),
        in_man & (lat < 40.737),
        in_man & (lat < 40.768),
        in_man,
        (lat >= 40.795) & (lon > -73.935),
        (lat < 40.737) & (lon >= -74.040) & (lon < -73.855),
        (lat < 40.800) & (lon >= -73.960),
    ]
    return np.select(conditions, AREAS[:8], default=AREAS[8])


# ----------------------------------------------------------------------------------------------
# Features. Only information known AT PICKUP (see ml_direction.md for the leakage rules).
# ----------------------------------------------------------------------------------------------
def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


AREA_COLS = {a: "area_" + _slug(a) for a in AREAS}
RATE_CODES = [2, 3, 4, 5, 6]            # code 1 (standard) is the reference level
RATE_COLS = {c: f"rate_{c}" for c in RATE_CODES}


def build_features(df, kind="tree", with_ratecode=False):
    """df needs: pickup_hour, pickup_dow, is_2016, passenger_count, vendorid, pickup_latitude,
    pickup_longitude, pickup_area (and ratecodeid when with_ratecode=True). Returns float32 frame."""
    X = pd.DataFrame(index=df.index)
    hour = df["pickup_hour"].to_numpy(dtype="float32")
    dow = df["pickup_dow"].to_numpy()
    if kind == "tree":
        X["pickup_hour"] = hour
        X["pickup_dow"] = dow.astype("float32")
    else:                                            # linear baseline needs smooth / one-hot encodings
        for k in (1, 2):
            X[f"hour_sin{k}"] = np.sin(2 * np.pi * k * hour / 24)
            X[f"hour_cos{k}"] = np.cos(2 * np.pi * k * hour / 24)
        for d in range(1, 7):
            X[f"dow_{d}"] = (dow == d).astype("float32")
    X["is_weekend"] = (dow >= 5).astype("float32")
    X["is_2016"] = df["is_2016"].to_numpy(dtype="float32")
    X["passenger_count"] = df["passenger_count"].to_numpy(dtype="float32")
    X["vendor_2"] = (df["vendorid"].to_numpy() == 2).astype("float32")
    X["pickup_lat"] = df["pickup_latitude"].to_numpy(dtype="float32")
    X["pickup_lon"] = df["pickup_longitude"].to_numpy(dtype="float32")
    area = df["pickup_area"].to_numpy()
    for a, c in AREA_COLS.items():
        X[c] = (area == a).astype("float32")
    if with_ratecode:
        rc = df["ratecodeid"].to_numpy()
        for code, c in RATE_COLS.items():
            X[c] = (rc == code).astype("float32")
    return X


def feature_group(col):
    """Map a model column to a human-readable feature group (used for SHAP / permutation importance)."""
    if col.startswith("area_"):
        return "pickup_area"
    if col.startswith("rate_"):
        return "rate_code"
    if col in ("pickup_lat", "pickup_lon"):
        return "pickup_lat_lon"
    if col.startswith(("hour_sin", "hour_cos")):
        return "pickup_hour"
    if col.startswith("dow_"):
        return "pickup_dow"
    return col


def group_columns(cols):
    groups = {}
    for i, c in enumerate(cols):
        groups.setdefault(feature_group(c), []).append(i)
    return groups


# ----------------------------------------------------------------------------------------------
# Serving: this class is what model.joblib contains. It behaves like a scikit-learn classifier:
# predict_proba(DataFrame with the app's raw inputs) -> n x 2 array of CALIBRATED probabilities.
# Raw inputs: pickup_area, VendorID, pickup_hour, pickup_dow, is_weekend, year, passenger_count,
#             pickup_latitude, pickup_longitude   (the training names, "year" and "VendorID" are converted here)
# ----------------------------------------------------------------------------------------------
class HighFareModel:
    def __init__(self, model, calibrator, threshold, feature_names, with_ratecode=False):
        self.model, self.calibrator, self.threshold = model, calibrator, float(threshold)
        self.feature_names, self.with_ratecode = list(feature_names), with_ratecode

    def _prepare(self, df):
        d = df.copy()
        if "is_2016" not in d:
            d["is_2016"] = (d["year"].astype(int) == 2016).astype(int)
        if "vendorid" not in d:
            d["vendorid"] = d["VendorID"].astype(str).astype(float).astype(int)
        return d

    def _features(self, df):
        return build_features(self._prepare(df), "tree", self.with_ratecode)[self.feature_names]

    def predict_proba(self, df):
        p = self.calibrator.predict(self.model.predict_proba(self._features(df))[:, 1])
        return np.column_stack([1 - p, p])

    def predict(self, df):
        return (self.predict_proba(df)[:, 1] >= self.threshold).astype(int)


def load_bundle(path):
    import joblib
    return joblib.load(path)


def predict_trips(model, df):
    """Adds high_fare_probability (calibrated) and high_fare_flag (tuned threshold)."""
    out = df.copy()
    out["high_fare_probability"] = model.predict_proba(df)[:, 1]
    out["high_fare_flag"] = (out["high_fare_probability"] >= model.threshold).astype(int)
    return out


def explain_trips(model, df):
    """Per-trip SHAP contributions (log-odds, before calibration) summed by feature group.
    Positive = pushes the trip towards 'high fare'. Needs xgboost."""
    import xgboost as xgb
    X = model._features(df)
    contrib = model.model.get_booster().predict(xgb.DMatrix(X, feature_names=list(X.columns)), pred_contribs=True)
    groups = group_columns(model.feature_names)
    res = pd.DataFrame({g: contrib[:, idx].sum(axis=1) for g, idx in groups.items()}, index=df.index)
    res["baseline"] = contrib[:, -1]
    return res
