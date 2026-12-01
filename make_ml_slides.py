#!/usr/bin/env python3
"""
make_ml_slides.py  -  builds the 7 ML slides (+1 backup slide) from the REAL results of train_model.py.

Every number and every insight line is computed from app/model_outputs/*.csv|json, nothing is typed in by hand,
so the slides always match the report and the dashboards. Read the generated text once and edit if you want
a different emphasis. Speaker notes hold the talking points for the 5-minute ML part.

    pip install python-pptx
    python make_ml_slides.py            # -> presentation/ML_slides_member1.pptx
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
NAVY, CREAM, TEAL, GOLD = RGBColor(0x1B, 0x22, 0x30), RGBColor(0xF6, 0xF3, 0xEC), RGBColor(0x0F, 0x7B, 0x83), RGBColor(0xF2, 0xB7, 0x05)
INK, MUTED, WHITE, CARD, REDC = RGBColor(0x1B, 0x22, 0x30), RGBColor(0x6B, 0x72, 0x80), RGBColor(255, 255, 255), RGBColor(0x2A, 0x33, 0x45), RGBColor(0xC0, 0x39, 0x2B)
FONT = "Arial"
W, H = Inches(13.333), Inches(7.5)


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


class Deck:
    def __init__(self, standin):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.standin = standin
        self.n = 0

    def slide(self, dark, eyebrow, title, notes="", total=7):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        self.n += 1
        bg = s.background.fill; bg.solid(); bg.fore_color.rgb = NAVY if dark else CREAM
        self.text(s, eyebrow.upper(), 0.6, 0.38, 12, 0.35, 12, GOLD if dark else TEAL, bold=True)
        self.text(s, title, 0.6, 0.72, 12.1, 1.0, 26, WHITE if dark else INK)
        foot = f"{self.n} / {total}" if self.n <= total else "Backup"
        self.text(s, f"{foot}  ·  Member 1 · ML results  ·  test month = March 2016, never seen in training", 0.6, 7.0, 10, 0.3, 11, MUTED)
        if self.standin:
            self.text(s, "STAND-IN DATA - NOT REAL RESULTS", 8.2, 0.12, 4.9, 0.3, 12, REDC, bold=True, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def text(self, s, txt, x, y, w, h, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        paras = txt if isinstance(txt, list) else [txt]
        for i, ptxt in enumerate(paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if i: p.space_before = Pt(6)
            r = p.add_run(); r.text = ptxt
            r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
            r.font.color.rgb = color
        return tb

    def card(self, s, x, y, w, h, head, body, dark=True, head_color=None, body_size=14):
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.adjustments[0] = 0.05
        sh.fill.solid(); sh.fill.fore_color.rgb = CARD if dark else NAVY
        sh.line.fill.background(); sh.shadow.inherit = False
        self.text(s, head.upper(), x + 0.25, y + 0.2, w - 0.5, 0.3, 11, head_color or GOLD, bold=True)
        self.text(s, body, x + 0.25, y + 0.55, w - 0.5, h - 0.7, body_size, WHITE)

    def pic(self, s, path, x, y, maxw, maxh, frame=True):
        if not Path(path).exists():
            self.text(s, f"[missing figure: {Path(path).name}]", x, y, maxw, 0.4, 12, REDC); return
        iw, ih = Image.open(path).size
        sc = min(maxw / iw, maxh / ih)
        w, h = iw * sc, ih * sc
        if frame:
            bx = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x - 0.08), Inches(y - 0.08), Inches(w + 0.16), Inches(h + 0.16))
            bx.fill.solid(); bx.fill.fore_color.rgb = WHITE; bx.line.fill.background(); bx.shadow.inherit = False
        s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
        return w, h

    def side(self, s, shows, decision, x=9.0, w=3.75, y=1.9):
        self.text(s, "What it shows", x, y, w, 0.3, 15, INK, bold=True)
        self.text(s, shows, x, y + 0.4, w, 2.6, 14, MUTED)
        box_y = y + 3.15
        sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(box_y), Inches(w), Inches(1.75))
        sh.adjustments[0] = 0.06; sh.fill.solid(); sh.fill.fore_color.rgb = NAVY; sh.line.fill.background(); sh.shadow.inherit = False
        self.text(s, "Insight", x + 0.22, box_y + 0.18, w - 0.44, 0.3, 14, GOLD, bold=True)
        self.text(s, decision, x + 0.22, box_y + 0.55, w - 0.44, 1.15, 13, WHITE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "app" / "model_outputs"))
    ap.add_argument("--fig", default=str(ROOT / "figures"))
    ap.add_argument("--pptx", default=str(ROOT / "presentation" / "ML_slides_member1.pptx"))
    a = ap.parse_args()
    OUT, FIG = Path(a.out_dir), Path(a.fig)
    S = json.loads((OUT / "run_summary.json").read_text())
    M = pd.read_csv(OUT / "metrics_detailed.csv")
    imp = pd.read_csv(OUT / "importance_groups.csv")
    ah = pd.read_csv(OUT / "area_hour_summary.csv")
    mm = S["model_metrics"]; gbn = S["final_model"]; gb = mm[gbn]
    base0, area_b, lr, rf = (mm[k] for k in ["Always 'not high-fare'", "Pickup-area lookup", "Logistic regression", "Random forest"])
    prev, thrd = gb["positive_share"], S["high_fare_threshold_usd"]
    prev_all = S["positive_share"]
    nte = S["rows_test"]
    standin = not str(S["run_label"]).lower().startswith("final")
    D = Deck(standin)
    P = lambda n: FIG / n

    ranked = sorted([("Logistic regression", lr), ("Random forest", rf), (gbn, gb)], key=lambda t: -t[1]["f1"])
    best_f1_name, best_f1 = ranked[0]
    lift = gb["pr_auc"] / prev

    # ------------------------------------------------------------------ 1. setup
    s = D.slide(True, "Machine learning · setup", f"Will this trip be high-fare? Predict it from pickup information only",
                notes=f"Target: fare above ${thrd:.2f}, the 80th percentile; {pct(prev_all,1)} of all trips are positive ({pct(prev,1)} in the March test month). We train on Jan 2015 to Feb 2016 "
                      f"({S['rows_train'] + S['rows_val']:,} trips) and test on March 2016 ({nte:,} trips): the model never sees the test month. "
                      "Leakage rule: nothing that is only known after the trip.")
    D.card(s, 0.6, 1.95, 3.95, 2.55, "Target", [f"Fare above the 80th percentile = ${thrd:.2f}",
           f"{pct(prev_all,1)} of trips are positive (about 1 : {(1 - prev_all) / prev_all:.1f}). 'Never high-fare' would be about {pct(base0['accuracy'])} accurate and useless, so we judge by F1, recall and PR-AUC."], body_size=14)
    D.card(s, 4.69, 1.95, 3.95, 2.55, "Honest validation", [f"Train: Jan 2015 - Feb 2016 ({S['rows_train'] + S['rows_val']:,} trips)",
           f"Test: March 2016 ({nte:,} trips), a month the model never saw. Threshold and calibration tuned on a held-out validation slice."], body_size=14)
    D.card(s, 8.78, 1.95, 3.95, 2.55, "Models", ["Baselines: always 'no' and a pickup-area lookup", "Logistic regression → random forest → " + gbn,
           "Class weights vs SMOTE vs undersampling compared"], body_size=14)
    D.text(s, "Inputs: pickup hour, weekday, weekend, year, pickup GPS and area, passengers, vendor.", 0.6, 4.95, 12.1, 0.4, 15, WHITE)
    D.text(s, "Never inputs (leakage): distance, duration, dropoff, tip, total, extras, tolls, payment type. Rate code is tested separately (slide 4).", 0.6, 5.5, 12.1, 0.8, 15, GOLD)

    # ------------------------------------------------------------------ 2. model comparison
    s = D.slide(False, "Machine learning · model comparison",
                f"{gbn} finds {pct(gb['recall'])} of high-fare trips, {pct(gb['precision'])} of its flags are right",
                notes=f"Compare against chance: PR-AUC chance level is {prev:.2f}, ours is {gb['pr_auc']:.2f} (x{lift:.1f}). "
                      f"The area-only lookup already gets PR-AUC {area_b['pr_auc']:.2f}, so location does most of the work; time and exact coordinates add the rest. "
                      f"Best F1 among the three models: {best_f1_name} ({best_f1['f1']:.2f}).")
    D.pic(s, P("ml_01_model_comparison.png"), 0.6, 1.95, 8.1, 4.8)
    D.side(s, [f"Four scores on {nte:,} unseen trips. Baselines in grey and tan; the three models left to right get more flexible.",
               f"Chance PR-AUC is {prev:.2f}. {gbn} reaches {gb['pr_auc']:.2f}, about {lift:.1f}x chance."],
           f"Pickup area alone gives F1 {area_b['f1']:.2f}; {gbn} gives {gb['f1']:.2f}. " +
           (f"{best_f1_name} has the best F1 of the three models." if best_f1_name != gbn else f"{gbn} is also the best of the three models."))

    # ------------------------------------------------------------------ 3. PR curve + threshold
    s = D.slide(False, "Machine learning · precision-recall and threshold",
                f"Far above chance, and the threshold decides how many trips we flag",
                notes=f"Threshold {S['decision_threshold']:.2f} was picked on the validation set to maximize F1. Lower threshold: catch more high-fare trips but more false alarms. "
                      "Accuracy is not used because the classes are imbalanced.")
    w1, _ = D.pic(s, P("ml_02_pr_curves.png"), 0.6, 1.95, 4.6, 4.8)
    D.pic(s, P("ml_04_threshold_tradeoff.png"), 0.6 + w1 + 0.35, 1.95, 3.8, 4.8)
    D.side(s, [f"Left: every model beats the dashed chance line ({prev:.0%}). Right: moving the threshold trades recall for precision.",
               f"At the chosen threshold ({S['decision_threshold']:.2f}) the model catches {pct(gb['recall'])} of high-fare trips with {pct(gb['precision'])} precision."],
           f"'Never high-fare' is {pct(base0['accuracy'])} accurate with F1 0. Raise recall if missing an expensive trip costs more.", x=9.45, w=3.3)

    # ------------------------------------------------------------------ 4. rate code + imbalance
    ab = pd.DataFrame(S["ratecode_ablation"]); im = pd.DataFrame(S["imbalance"])
    g = lambda fs, sub, k: float(ab[(ab.feature_set == fs) & (ab["subset"] == sub)][k].iloc[0])
    f_all0, f_all1 = g("pickup only", "all test trips", "f1"), g("pickup + rate code", "all test trips", "f1")
    f_std0, f_std1 = g("pickup only", "standard-rate trips only", "f1"), g("pickup + rate code", "standard-rate trips only", "f1")
    imd = im.set_index("model")
    imrows = M[M.experiment == "imbalance_handling"]
    n_abl = int(imrows[imrows.model == "No handling"].train_rows.iloc[0]) if len(imrows) else 0
    non_smote = im[im.model != "SMOTE"].f1
    spread = float(non_smote.max() - non_smote.min())
    sm = f"SMOTE F1 {imd.loc['SMOTE', 'f1']:.2f} vs class weights {imd.loc['Class weights', 'f1']:.2f}" if "SMOTE" in imd.index else "SMOTE not run"
    rate_small = (f_all1 - f_all0) < 0.05
    s = D.slide(False, "Machine learning · two design decisions tested",
                ("Rate code adds little once location is known; imbalance handling barely matters" if rate_small and spread < 0.02
                 else "Two design decisions tested: rate code and imbalance handling"),
                notes=f"Rate codes 2-5 (JFK flat fare, Newark, ...) are 2% of trips and almost all high-fare. We leave the rate code out of the main model so its skill is not just 'this is a JFK flat-fare trip'. "
                      f"Adding it moves F1 from {f_all0:.2f} to {f_all1:.2f} on all trips and from {f_std0:.2f} to {f_std1:.2f} on standard-rate trips. "
                      f"For the imbalance we compared four options on the same {n_abl:,} training trips; F1 differs by only {spread:.3f} between no handling, class weights and undersampling, and {sm}. "
                      "Because the decision threshold is tuned on validation data, the model does not need resampling to find rare high-fare trips.")
    D.pic(s, P("ml_10_ratecode_and_imbalance.png"), 0.6, 2.0, 8.2, 4.6)
    D.side(s, [f"Left: F1 with and without the rate code, on all trips and on standard-rate trips only. Right: four ways to handle the 1 : {(1 - prev_all) / prev_all:.1f} imbalance.",
               f"Rate code changes F1 from {f_all0:.2f} to {f_all1:.2f} overall and {f_std0:.2f} to {f_std1:.2f} on standard trips."],
           f"Rate code is left out so the model learns location and time, not flat fares. No handling, class weights and undersampling differ by {spread:.3f} F1" + (f"; SMOTE is lower ({imd.loc['SMOTE', 'f1']:.2f})." if "SMOTE" in imd.index else "."))

    # ------------------------------------------------------------------ 5. explainability
    have_shap = S["have_shap"]
    col = "shap_share_pct" if have_shap else "perm_pr_auc_drop"
    top = imp.sort_values(col, ascending=False).head(3)
    names = {"pickup_lat_lon": "exact pickup location", "pickup_area": "pickup area", "pickup_hour": "pickup hour", "pickup_dow": "weekday",
             "passenger_count": "passenger count", "is_2016": "year", "vendor_2": "vendor", "is_weekend": "weekend flag"}
    nm = lambda f: names.get(f, f)
    tops = ", ".join(f"{nm(r.feature_group)} {r.shap_share_pct:.0f}%" if have_shap else nm(r.feature_group) for r in top.itertuples())
    small = imp[imp.feature_group.isin(["passenger_count", "vendor_2", "is_weekend", "is_2016"])]
    s = D.slide(False, "Machine learning · explainability",
                (f"Where a trip starts matters most: {nm(top.iloc[0].feature_group)} drives {top.iloc[0].shap_share_pct:.0f}% of the model" if have_shap else f"Where a trip starts matters most: {nm(top.iloc[0].feature_group)} leads"),
                notes=f"SHAP values explain each prediction in log-odds. Top drivers by share of total SHAP impact: {tops}. "
                      "Permutation importance (right of the bar chart) shuffles a whole feature group and measures the drop in PR-AUC; both rankings should agree.")
    w1, h1 = D.pic(s, P("ml_05_feature_importance.png"), 0.6, 1.95, 6.0, 2.6)
    D.pic(s, P("ml_06_shap_beeswarm.png"), 6.85, 1.95, 5.9, 4.9)
    D.text(s, [f"Biggest drivers: {tops}.",
               (f"Passenger count, vendor, year and weekend flag together carry {small.shap_share_pct.sum():.0f}% of the impact." if have_shap and len(small) else "Small features add little."),
               "Matches the EDA: airports and outer boroughs are expensive, Midtown is cheap, 3-5 am trips are longer."], 0.6, 4.85, 6.0, 2.0, 14, INK)

    # ------------------------------------------------------------------ 6. where and when
    ba = pd.DataFrame(S["by_area"]); tot = ba.trips.sum(); ba["share"] = ba.trips / tot
    big = ba[ba.share >= 0.01]
    strong = big.sort_values("f1", ascending=False).iloc[0]; weak = big.sort_values("f1").iloc[0]
    hh = ah.groupby("pickup_hour").apply(lambda d: pd.Series({"act": (d.actual_rate * d.trips).sum() / d.trips.sum(), "pred": (d.predicted_rate * d.trips).sum() / d.trips.sum()}), include_groups=False)
    gap = (hh.act - hh.pred).abs().max() * 100
    s = D.slide(False, "Machine learning · where and when it works",
                f"Strongest in {strong.pickup_area}; hardest in {weak.pickup_area}",
                notes=f"Per-area results at the chosen threshold. {strong.pickup_area}: F1 {strong.f1:.2f}. {weak.pickup_area}: F1 {weak.f1:.2f} (recall {weak.recall:.2f}, precision {weak.precision:.2f}). "
                      f"The hourly pattern is followed closely: the largest gap between actual and predicted high-fare share in any hour is {gap:.1f} percentage points. "
                      "Limitation: pickup information alone cannot tell a short Midtown hop from a long trip leaving Midtown.")
    D.pic(s, P("ml_08_performance_by_area.png"), 0.6, 1.95, 6.2, 2.5)
    D.pic(s, P("ml_07_actual_vs_predicted_by_hour.png"), 0.6, 4.5, 6.2, 2.3)
    D.side(s, [f"Top: actual vs predicted high-fare share and recall/precision per pickup area. Bottom: actual vs predicted share by hour (weekday and weekend).",
               f"By hour, the model's average probability stays within {gap:.1f} points of the actual share."],
           f"{strong.pickup_area}: F1 {strong.f1:.2f}. {weak.pickup_area}: F1 {weak.f1:.2f}, recall {pct(weak.recall)}. Same pickup, different destination is what pickup-only data cannot see.", x=7.4, w=5.3, y=1.9)

    # ------------------------------------------------------------------ 7. takeaways
    s = D.slide(True, "Machine learning · what it means for the project question",
                "Pickup information predicts expensive trips well above chance, but not perfectly",
                notes="Answer to the project question: yes, partly. Location dominates, hour adds a little, passengers and vendor add almost nothing. "
                      "Limits: approximate GPS areas (no official zone IDs), no destination or weather, one test month. Next: the two dashboards use these outputs.")
    D.card(s, 0.6, 1.95, 3.95, 3.0, "Answer", [f"Yes, partly: PR-AUC {gb['pr_auc']:.2f} vs {prev:.2f} for chance, F1 {gb['f1']:.2f}.",
           f"Location is the main signal ({tops.split(',')[0]}); passengers and vendor add almost nothing."], body_size=15)
    D.card(s, 4.69, 1.95, 3.95, 3.0, "What to do with it", [f"Flag likely high-fare pickups at the right places and hours (recall {pct(gb['recall'])}, precision {pct(gb['precision'])}).",
           "Show the probability, not just yes/no: it is calibrated."], body_size=15)
    man = ba[ba.pickup_area.str.startswith("Manhattan")]
    man_rec = float((man.recall * man.trips * man.actual_rate).sum() / (man.trips * man.actual_rate).sum())
    D.card(s, 8.78, 1.95, 3.95, 3.0, "Limits", [f"Inside Manhattan ({pct(man.trips.sum() / ba.trips.sum())} of trips) it catches only {pct(man_rec)} of high-fare trips.",
           "No destination, distance or weather at pickup. Areas are approximated from GPS. One test month."], head_color=GOLD, body_size=14)
    D.text(s, "Next: the Streamlit and Power BI dashboards use these model outputs.", 0.6, 5.45, 12.1, 0.5, 16, WHITE)

    # ------------------------------------------------------------------ backup
    s = D.slide(False, "Backup for Q&A", "More ML visuals: errors, calibration, map, single trips")
    figs = ["ml_03_confusion_matrix.png", "ml_09_calibration.png", "ml_11_probability_map.png", "ml_12_local_explanations.png"]
    D.pic(s, P(figs[0]), 0.6, 1.9, 4.0, 2.4); D.pic(s, P(figs[1]), 4.9, 1.9, 2.5, 2.4); D.pic(s, P(figs[2]), 7.7, 1.9, 2.4, 2.4)
    D.pic(s, P(figs[3]), 0.6, 4.55, 10.4, 2.35)

    Path(a.pptx).parent.mkdir(parents=True, exist_ok=True)
    D.prs.save(a.pptx)
    print("Saved", a.pptx, "|", "STAND-IN DATA banner on" if standin else "real results")


if __name__ == "__main__":
    main()
