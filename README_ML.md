# ML part (Member 1): how to run

## 1. Run in Colab (GPU runtime: Runtime > Change runtime type > T4)
1. Put `yellow_taxi_clean.parquet` in **My Drive > nyc-taxi** (same file everyone uses).
2. Open `colab_train_model.ipynb` in Colab and run all cells. (Or by hand:)
```
!git clone https://github.com/vamsikrishnabethapudi02-web/nyc-taxi-project.git && cd nyc-taxi-project
!pip -q install xgboost imbalanced-learn pyarrow python-pptx
!python train_model.py --data /content/drive/MyDrive/nyc-taxi/yellow_taxi_clean.parquet
!python make_ml_slides.py
```
Expected: roughly 10-20 min on Colab (GPU speeds up XGBoost; random forest and SMOTE run on CPU).
Quick check first: add `--quick 500000` to train on a 500k-row slice (about 2 min).

## 2. What you get
| Output | Used by |
|---|---|
| `app/model_outputs/metrics.csv`, `predictions_test.csv`, `importance.csv` | **Power BI (Sai)** |
| `app/model_outputs/model.joblib`, `app/taxi_model_utils.py`, `area_centroids.csv`, `shap_sample.csv`, `performance_by_area.csv`, `area_hour_summary.csv`, curves | **Streamlit (Geethaamruth)** |
| `figures/ml_01 ... ml_12 *.png` (12 ML visuals) | slides + report |
| `presentation/ML_slides_member1.pptx` (6-7 slides + 1 backup, speaker notes) | **Vamsi** (merge) |
| `app/model_outputs/results_for_chat.txt` | paste F1 / recall / PR-AUC in the group chat |
| `ml_results_summary.md`, `run_summary.json` | report section 5 |

Download `app/model_outputs/`, `figures/`, `presentation/` from Colab (zip them: `!zip -r ml_out.zip app/model_outputs figures presentation ml_results_summary.md`) and commit them.

## 3. For the Streamlit app
`pip install streamlit plotly pandas joblib pyarrow scikit-learn xgboost` (use the same scikit-learn / xgboost versions printed in `model.joblib`'s bundle: `bundle["versions"]`).
```python
from taxi_model_utils import load_bundle, predict_trips, explain_trips, assign_area
bundle = load_bundle("app/model_outputs/model.joblib")
trips = pd.DataFrame([{"pickup_hour": 17, "pickup_dow": 4, "is_2016": 1, "passenger_count": 1, "vendorid": 2,
                       "pickup_latitude": 40.758, "pickup_longitude": -73.9855}])
trips["pickup_area"] = assign_area(trips.pickup_latitude, trips.pickup_longitude)
predict_trips(bundle, trips)   # high_fare_probability (calibrated) + high_fare_flag
explain_trips(bundle, trips)   # per-feature-group SHAP contributions (log-odds)
```

## 4. Method in one paragraph
Binary classification: fare > 80th percentile ($16.00). Inputs known at pickup only (hour, weekday, year, GPS, area, passengers, vendor). Time split: train Jan 2015 - Feb 2016, test March 2016; a random 10% of train is held out for early stopping, calibration (isotonic) and choosing the decision threshold (max F1). Models: always-no and area-lookup baselines, logistic regression, random forest, XGBoost. Ablations: rate code on/off, class weights vs SMOTE vs undersampling vs none. Explainability: SHAP (XGBoost) and grouped permutation importance.

## 5. Notes
- `dev/make_synthetic_data.py` creates STAND-IN data for testing the code. Its numbers mean nothing; slides built from it carry a red "STAND-IN DATA" banner.
- Month is not a feature: with a time split the test month never appears in training, so only a 2016 flag is used.
- Random forest trains on 300k rows and logistic regression on 1.5M for speed (`--rf-rows`, `--lr-rows`).
