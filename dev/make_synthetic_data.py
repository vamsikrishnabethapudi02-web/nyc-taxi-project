"""DEV ONLY: builds a STAND-IN dataset shaped like yellow_taxi_clean.parquet so train_model.py can be tested
without the 11.5M-row file. The numbers it produces mean NOTHING for the project. Never use them in slides/report."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import taxi_model_utils as U

def make(n, out, seed=0):
    rng = np.random.RandomState(seed)
    mix = {"JFK Airport": .02, "LaGuardia Airport": .023, "Manhattan: below 14th St": .206, "Manhattan: 14th to 59th St": .495,
           "Manhattan: above 59th St": .226, "Bronx": .002, "Brooklyn": .012, "Queens": .014}
    mix["Other (Staten Is., NJ, edges)"] = 1 - sum(mix.values())
    areas = rng.choice(list(mix), n, p=list(mix.values()))
    lat = np.zeros(n); lon = np.zeros(n)
    for a in mix:
        idx = np.where(areas == a)[0]
        need = idx
        while len(need):
            la = rng.uniform(40.58, 40.92, len(need)); lo = rng.uniform(-74.05, -73.75, len(need))
            ok = U.assign_area(la, lo) == a
            lat[need[ok]] = la[ok]; lon[need[ok]] = lo[ok]; need = need[~ok]
    t0 = {"2015-01": 0.27, "2016-01": 0.23, "2016-02": 0.24, "2016-03": 0.26}
    months = rng.choice(list(t0), n, p=list(t0.values()))
    day = rng.randint(1, 29, n); hour = rng.choice(24, n, p=np.r_[np.full(6, .02), np.full(4, .05), np.full(8, .045), np.full(6, .06)] / (6*.02+4*.05+8*.045+6*.06))
    ts = pd.to_datetime([f"{m}-{d:02d}" for m, d in zip(months, day)]) + pd.to_timedelta(hour, "h") + pd.to_timedelta(rng.randint(0, 3600, n), "s")
    base = {"JFK Airport": 3.9, "LaGuardia Airport": 3.3, "Queens": 2.9, "Brooklyn": 2.8, "Bronx": 2.8}
    mu = np.array([base.get(a, 2.2) for a in areas]) + 0.25 * np.isin(hour, [3, 4, 5]) - 0.1 * np.isin(hour, [17, 18, 19]) + rng.normal(0, .55, n)
    fare = np.round(np.exp(mu) * 1.0, 1).clip(3, 200)
    rate = np.where((areas == "JFK Airport") & (rng.rand(n) < .8), 2, np.where(rng.rand(n) < .003, rng.choice([3, 4, 5], n), 1))
    fare = np.where(rate == 2, 52.0, fare)
    df = pd.DataFrame({"vendorid": rng.choice([1, 2], n), "tpep_pickup_datetime": ts, "passenger_count": rng.choice([1, 2, 3, 4, 5, 6], n, p=[.7, .14, .05, .03, .05, .03]),
                       "pickup_longitude": lon, "pickup_latitude": lat, "ratecodeid": rate, "fare_amount": fare})
    df.to_parquet(out)
    print("wrote", out, len(df))

if __name__ == "__main__":
    make(int(sys.argv[1]), sys.argv[2])
