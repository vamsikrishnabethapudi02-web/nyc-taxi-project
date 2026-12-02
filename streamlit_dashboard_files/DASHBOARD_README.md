# Streamlit dashboard: "Will this NYC taxi trip be high-fare?"

DATA-230 Group 9 · final presentation · interactive dashboard #1 (Streamlit, presented by Sai)
Dashboard #2 is Power BI (Geethaamruth). The mid-presentation dashboard was Tableau (Vamsi).

Live app: **[paste Streamlit Cloud link here]**

## What it shows

The app reads the final model run in `app/model_outputs/` (XGBoost, trained Jan 2015 + Jan–Feb 2016,
tested on March 2016, 2,975,023 trips). Headline numbers use the full test month; the interactive charts use the
150,000-trip random sample in `predictions_test.csv`.

| Tab | Content |
|---|---|
| 📊 Overview | 6 KPI tiles, model comparison (F1 + PR-AUC, switch trip subset), confusion matrix, F1 by area, actual vs predicted by hour |
| 🎯 Model performance | live KPI tiles, PR / ROC curves with the current operating point, threshold trade-off, live confusion matrix, calibration, rate-code ablation, metrics table |
| 🗺️ Where & when | area × hour heatmap (actual / predicted / F1 / recall), actual vs predicted by area, pickup map coloured by probability or outcome |
| 🧮 Trip predictor | pick a spot (18 NYC landmarks or custom lat/lon), day, hour, passengers, vendor → calibrated probability, day × hour what-if grid, same time at other spots, real nearby trips |

The filter bar at the top (model, decision threshold, weekday/weekend, hours, pickup area) applies to every tab.

**Switching the model.** Every chart follows the selected model (XGBoost, random forest, logistic regression,
airport rule, XGBoost + rate code):
- Overview tiles, confusion matrix and the Performance tab (with no filters, at the tuned threshold) show that model's
  **exact full-test-month results** from `metrics.csv`, identical to the ML report.
- The threshold starts at the model's exact tuned value (e.g. 0.2078 for logistic regression).
- Per-area, area × hour and calibration charts use the full-test files for XGBoost; for the other models they are
  computed from the 150,000-trip sample at the same tuned threshold (the chart title says which).
- The Trip predictor always uses XGBoost, the only model saved to disk.

## Run it on your laptop

Use Python 3.12 (3.10–3.13 also work). From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```
Opens at http://localhost:8501.

`scikit-learn==1.6.1` and `xgboost==3.4.1` are pinned because `model.joblib` was saved with them.
If the Trip predictor shows a yellow "model could not be loaded" note, the versions do not match.

**macOS only:** if you see `Library not loaded: ... libomp.dylib`, run `brew install libomp`
(or use conda: `conda create -n taxi python=3.12 && conda activate taxi && conda install -c conda-forge xgboost=3.4.1`,
then `pip install -r app/requirements.txt`).

## Put it online (Streamlit Community Cloud, free)

1. Push `app/`, `.streamlit/config.toml` and this README to GitHub (the repo must be public).
2. Go to https://share.streamlit.io → sign in with GitHub → **Create app** → *Deploy a public app from GitHub*.
3. Repository `vamsikrishnabethapudi02-web/nyc-taxi-project`, branch `main`, main file `app/streamlit_app.py`.
4. **Advanced settings → Python version 3.12 (required: the default is the newest Python, where scikit-learn 1.6.1 may not install).** Deploy. The first build takes a few minutes (xgboost is large).
5. Optional: set a custom subdomain such as `nyc-taxi-group9` so the link fits on a slide.
6. Paste the link at the top of this file, in the main README and on the title slide.

Streamlit Cloud uses `app/requirements.txt` (next to the app), not the heavier root `requirements.txt`.

## 2-minute demo path

1. **Overview** (25 s): F1 0.458, PR-AUC 2.6× chance; switch the comparison to *Manhattan only* to show where it is hard.
2. **Model performance** (35 s): drag the threshold from 0.23 to 0.50 → recall falls, precision rises, the
   confusion matrix and trade-off chart update. Reset it.
3. **Where & when** (25 s): heatmap → *F1*: airports strong at every hour, Manhattan weak.
4. **Trip predictor** (35 s): Times Square, Friday 18:00 → 13% (not flagged) → hour 05:00 → 52% (flagged) → JFK Terminal 4 → 87%.
