# Sai: slides 2–3 (recap), slide 11 (Streamlit) and the demo

All numbers below come from Shashidhar's final run (`run_summary.json`) and Member 1's `cleaning_summary.json`.

---

## Slide 2 · Recap: data and question

**Title:** NYC Yellow Taxi trips: the data

- Source: NYC TLC trip records (Kaggle), Jan 2015 + Jan–Mar 2016, **47.2M trips**
- Random 25% sample → **11.8M rows**, 11 cleaning rules → **11.5M clean trips (97.3% kept)**
- 19 raw → 27 columns (added duration, speed, hour, weekday, weekend, tip %)
- **Question:** How do time and place shape fares, and can we predict a **high-fare trip (fare > $16, top 20%)**
  using only what is known at pickup?

*Speaker notes (≈30 s):* "Quick reminder of our data: 47 million NYC yellow-taxi trips. We sampled a quarter of each
month and cleaned it down to 11.5 million trips; the biggest removals were GPS points outside NYC and impossible
durations. Our question has two halves: what drives fares, and can we flag a high-fare trip at the moment of pickup."

## Slide 3 · Recap: what the EDA told us (and the decisions it led to)

| EDA finding | Decision for the ML |
|---|---|
| Airports are > 93% high-fare; Midtown is cheapest | Pickup **location** is the key input: GPS + 9 pickup areas |
| Early-morning trips are longer and pricier | Use **pickup hour** and weekday |
| Only 19% of trips are high-fare (1 : 4.3) | Judge by **F1 / recall / PR-AUC**, not accuracy; class weights + tuned threshold |
| Distance, duration, tip, dropoff are known only after the trip | **Excluded** to avoid leakage; rate code tested separately |

*Speaker notes (≈30 s):* "The EDA shaped every modelling choice. Location and hour mattered most, so those are
our inputs. High-fare trips are rare, so we don't report accuracy. And anything known only after the ride,
like distance, is left out, so the model is honest about what it can know at pickup."

---

## Slide 11 · Interactive dashboard 1: Streamlit

**Title:** Streamlit app: explore, stress-test and use the model
**Link:** [Streamlit Cloud URL] · Repo: github.com/vamsikrishnabethapudi02-web/nyc-taxi-project

Put 2 screenshots on the slide (Overview tab + Trip predictor tab), and 3 bullets:

- **Live ML results:** move the decision threshold and recall, precision, the PR curve and the confusion matrix update
- **Where it works:** area × hour heatmap and pickup map show strong airports, weak Manhattan
- **Decision tool:** pick a spot, day and hour → calibrated chance of a high-fare trip, plus what-if by time and place

*Speaker notes (≈15 s before switching to the live demo):* "Our first dashboard is a Streamlit web app built in
Python directly on the trained model. Four tabs follow our story: results, performance, where and when it works,
and a live predictor. Let me show it."

## 2-minute live demo (Sai)

| Time | Tab | Do | Say |
|---|---|---|---|
| 0:00 | Overview | point at KPI row; set *Trips* = *Manhattan only* | "F1 0.46, PR-AUC 2.6× chance. In Manhattan it's much harder, since destination is unknown at pickup." |
| 0:20 | Model performance | drag threshold 0.23 → 0.50, then back | "Higher threshold: fewer false alarms but we miss more high-fare trips. 0.23 was tuned on validation for best F1." |
| 0:50 | Model performance | point at calibration | "Probabilities sit on the diagonal, so 40% really means about 4 in 10." |
| 1:00 | Where & when | heatmap → *F1* | "Airports bright at every hour; Manhattan is the weak spot." |
| 1:25 | Trip predictor | Times Square, Fri 18:00 (13%) → 05:00 (52%, flagged) → JFK T4 (87%) | "Early morning in Midtown crosses the threshold; JFK pickups are high-fare at every hour (91–99% in the test month)." |
| 2:00 | | | hand over to Power BI (Geethaamruth) |

**Before class:** open the app 10 minutes early (free Streamlit apps sleep after inactivity and take ~1 min to wake),
and keep a local copy running (`streamlit run app/streamlit_app.py`) as a backup.

## Likely Q&A

- **Why Streamlit?** Python-native, so the app loads the real trained model and scores any trip live;
  Power BI shows the same results for business users.
- **Why is the threshold 0.23 and not 0.5?** Only 20% of trips are positive; 0.23 maximises F1 on the validation
  set. The dashboard lets you see the trade-off.
- **Why not use rate code?** It nearly fixes the fare (JFK flat rate). With it F1 rises on all trips (0.458 → 0.487)
  but not on standard-rate trips (0.419 → 0.415), so the gain is not real pickup skill.
- **Is the map/predictor using the real model?** Yes, `model.joblib` (XGBoost + isotonic calibration). The
  interactive charts use a 150k random sample of the 2.98M test trips; KPI cards use all of them.
- **Biggest limitation?** No destination at pickup: a Midtown pickup can be a $7 hop or a $52 JFK ride.
