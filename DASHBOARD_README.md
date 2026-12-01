# Streamlit dashboard: "Will this NYC taxi trip be high-fare?"

DATA-230 Group 9 · final presentation · interactive dashboard #1 (Streamlit)

## What is in this folder

```
train_model.py              trains the models and writes app/model_outputs/
app/streamlit_app.py        the dashboard
.streamlit/config.toml      colours (orange / navy, same as our slides)
requirements.txt
```

Copy all of these into the **root of the repo** (`nyc-taxi-project/`).

## Step 1: Train the model (Google Colab, about 5–10 min)

1. Open a new Colab notebook. Upload `train_model.py` and `yellow_taxi_clean_1.parquet`
   (or mount Google Drive where the parquet is).
2. Run:
   ```python
   !pip install -q shap
   !python train_model.py --input yellow_taxi_clean_1.parquet --out app/model_outputs
   import sklearn; print(sklearn.__version__)   # write this version down
   ```
3. Download the whole `app/model_outputs/` folder (zip it with `!zip -r outputs.zip app/model_outputs`).
4. Unzip it into `nyc-taxi-project/app/model_outputs/` on your laptop.

The script prints each model's F1, recall and PR-AUC as it goes. Copy those numbers into the slides.

**Files produced** (Sai's Power BI dashboard can use the same CSVs):

| File | Content |
|---|---|
| `metrics.csv` | precision, recall, F1, PR-AUC, ROC-AUC per model, for all / non-airport / Manhattan trips |
| `predictions_test.csv` | 200,000 March 2016 test trips, actual label + each model's probability |
| `importance.csv` | permutation importance of each input |
| `shap_sample.csv` | SHAP values for 3,000 trips (if `shap` installed) |
| `curves.csv` | precision-recall and ROC curve points |
| `model.joblib`, `metadata.json` | best model + settings |

## Step 2: Run the dashboard on your laptop (Windows)

```bash
cd nyc-taxi-project
pip install streamlit plotly pandas scikit-learn==<version from Colab> joblib pyarrow
streamlit run app/streamlit_app.py
```
It opens in the browser at http://localhost:8501.

Use the **same scikit-learn version** as Colab, otherwise `model.joblib` may not load.

## Step 3: Put it online (free link for the slides)

1. Commit `train_model.py`, `app/`, `.streamlit/`, `requirements.txt` to GitHub (repo must be public).
   In `requirements.txt` pin `scikit-learn==<version from Colab>`.
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app** →
   repo `vamsikrishnabethapudi02-web/nyc-taxi-project`, branch `main`, file `app/streamlit_app.py` → Deploy.
3. Put the link on the title slide and in the README.

`.gitignore` blocks `data/processed/*.parquet` but not `app/model_outputs/`, which is what we want
(those files are small: about 30 MB in total). If the script warns that `model.joblib` is over 100 MB,
lower the random forest's `max_depth` in `train_model.py` and re-run.

## The 5 tabs (demo order, about 2 minutes)

1. **Overview:** KPI cards, model comparison (switch All / Non-airport / Manhattan), auto-written insights.
2. **Model performance:** PR and ROC curves, live confusion matrix, threshold trade-off.
   *Demo: drag the threshold slider and watch recall and precision trade off.*
3. **Where & when:** actual vs predicted by area and hour, weekday×hour heatmap, map coloured by probability
   or by model outcome (false alarms / misses).
4. **Explainability:** permutation importance, SHAP summary, SHAP by area and by hour, RatecodeID leakage check.
5. **Trip predictor:** pick area, day, hour → probability gauge + "what if a different hour / area" charts.
   *Demo: Midtown Friday 6 pm, then switch to JFK.*

Sidebar controls apply to every tab: model, weekday/weekend, decision threshold.

## Method in one paragraph (for the report)

Target: fare above the 80th percentile of training fares. Inputs are only what is known at pickup
(hour, weekday, weekend flag, year, pickup area, pickup latitude/longitude, passenger count, vendor);
distance, duration, dropoff, tip and total are excluded to avoid leakage. Pickup areas are 9 GPS-based groups
(JFK, LaGuardia, three Manhattan bands, Brooklyn, Queens, Bronx, other). Training uses January 2015 and
January–February 2016; testing uses March 2016, a month the model never sees. Three models with class
weights for the 1:4 imbalance (logistic regression, random forest, histogram gradient boosting) are compared
to a rule baseline ("airport pickup = high-fare"). The decision threshold is set by the best F1 on a
validation split, and the best model is chosen by validation PR-AUC. Evaluation uses precision, recall, F1
and PR-AUC on all, non-airport and Manhattan trips. Explainability: permutation importance and SHAP.
A variant with RatecodeID is reported separately, because rate code 2 (JFK flat fare) partly encodes the target.
