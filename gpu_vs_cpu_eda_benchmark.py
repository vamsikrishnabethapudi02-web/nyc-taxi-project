"""
gpu_vs_cpu_eda_benchmark.py  -  DATA-230 Group 9 (NYC Yellow Taxi)

Times the SAME EDA operations on the SAME clean file with pandas (CPU) and RAPIDS cuDF (GPU),
for the report's "GPU-accelerated EDA vs CPU" comparison.

Run in Google Colab with a GPU runtime (Runtime > Change runtime type > T4 GPU):
    from google.colab import drive; drive.mount('/content/drive')
    !python gpu_vs_cpu_eda_benchmark.py /content/drive/MyDrive/nyc-taxi/yellow_taxi_clean.parquet

Writes:
    gpu_vs_cpu_eda_benchmark.csv   one row per operation: pandas seconds, cuDF seconds, speed-up
    gpu_vs_cpu_eda_benchmark.png   bar chart for the report
and prints a table you can paste into the report.
"""
import statistics
import subprocess
import sys
import time

import pandas as pd

PATH = sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/nyc-taxi/yellow_taxi_clean.parquet"
WANTED = ["tpep_pickup_datetime", "pickup_hour", "pickup_dow", "fare_amount", "tip_pct",
          "payment_type", "pickup_latitude", "pickup_longitude"]
HIGH_FARE = 16.00   # 80th percentile cut-off used in the project
REPS = 3            # each operation is run 3 times; the median time is reported

try:
    import cudf
    cudf.Series([1, 2, 3]).sum()          # warm-up: CUDA start-up is not counted
    HAS_GPU = True
except Exception as e:                    # noqa: BLE001
    print(f"cuDF not available ({e}). Use a Colab GPU runtime. Running pandas only.")
    HAS_GPU = False


def timed(fn, reps=REPS):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        if hasattr(out, "shape"):         # make sure the result really exists
            _ = out.shape
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def benchmark(lib):
    import pyarrow.parquet as pq
    cols = [c for c in WANTED if c in pq.read_schema(PATH).names]
    res = {}
    t = time.perf_counter()
    df = lib.read_parquet(PATH, columns=cols)
    res["Load clean parquet"] = time.perf_counter() - t
    res["Pickups by weekday x hour (heatmap)"] = timed(lambda: df.groupby(["pickup_dow", "pickup_hour"]).size())
    res["Average fare by hour"] = timed(lambda: df.groupby("pickup_hour")["fare_amount"].mean())
    if "tip_pct" in cols and "payment_type" in cols:
        res["Median card tip % by hour"] = timed(
            lambda: df[df["payment_type"] == 1].groupby("pickup_hour")["tip_pct"].median())
    res["High-fare share by hour"] = timed(
        lambda: df.assign(hf=(df["fare_amount"] > HIGH_FARE).astype("float32")).groupby("pickup_hour")["hf"].mean())
    res["Trips and average fare per day"] = timed(
        lambda: df.assign(day=df["tpep_pickup_datetime"].dt.floor("D")).groupby("day")["fare_amount"].agg(["count", "mean"]))
    res["Map grid: pickups per 0.005 deg cell"] = timed(
        lambda: df.assign(la=(df["pickup_latitude"] * 200).round(), lo=(df["pickup_longitude"] * 200).round())
        .groupby(["la", "lo"]).size())
    res["Sort all trips by fare"] = timed(lambda: df.sort_values("fare_amount"))
    n = len(df)
    del df
    return res, n


cpu, n = benchmark(pd)
rows = [{"operation": k, "pandas_cpu_s": round(v, 3)} for k, v in cpu.items()]
if HAS_GPU:
    gpu, _ = benchmark(cudf)
    for r in rows:
        g = gpu.get(r["operation"])
        r["cudf_gpu_s"] = round(g, 3) if g is not None else None
        r["speedup_x"] = round(r["pandas_cpu_s"] / g, 1) if g else None
out = pd.DataFrame(rows)
total = out[["pandas_cpu_s"] + (["cudf_gpu_s"] if HAS_GPU else [])].sum()
out.to_csv("gpu_vs_cpu_eda_benchmark.csv", index=False)

try:
    gpu_name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
except Exception:                         # noqa: BLE001
    gpu_name = "no GPU"
print(f"\nRows: {n:,} | GPU: {gpu_name} | median of {REPS} runs per operation (load: 1 run)\n")
print(out.to_markdown(index=False) if hasattr(out, "to_markdown") else out.to_string(index=False))
print("\nTotal seconds:", total.to_dict())
if HAS_GPU:
    print(f"Overall speed-up: {total['pandas_cpu_s'] / total['cudf_gpu_s']:.1f}x")

if HAS_GPU:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), dpi=200)
    y = range(len(out))[::-1]
    ax.barh([i + 0.2 for i in y], out["pandas_cpu_s"], height=0.4, color="#B8BDC4", label="pandas (CPU)")
    ax.barh([i - 0.2 for i in y], out["cudf_gpu_s"], height=0.4, color="#1B7A85", label=f"cuDF ({gpu_name})")
    for i, r in zip(y, out.itertuples()):
        ax.text(r.pandas_cpu_s * 1.1, i + 0.2, f"{r.pandas_cpu_s:.2f}s", va="center", fontsize=7)
        ax.text(r.cudf_gpu_s * 1.1, i - 0.2, f"{r.cudf_gpu_s:.2f}s ({r.speedup_x}x)", va="center", fontsize=7)
    ax.set_yticks(list(y))
    ax.set_yticklabels(out["operation"], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Seconds (log scale, lower is better)")
    ax.set_title(f"Same EDA on {n:,} trips: pandas vs RAPIDS cuDF", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    plt.savefig("gpu_vs_cpu_eda_benchmark.png")
    print("Chart saved: gpu_vs_cpu_eda_benchmark.png")
