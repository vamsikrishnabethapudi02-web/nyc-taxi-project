# Requirements checklist: Power BI dashboard (Sai, Member 2)

**Source:** `DATA230_Lecture14_ManifoldLearning (1).pdf`, slides 4–17 ("Group Project", "Final presentation: Requirement", both grading rubrics, "Grading Policy"). Each requirement below is quoted from those slides.

**Sai's portion** comes from `ML_final_package/README_ML.md` and `GROUP_CHAT_MESSAGE.txt`: build the **Power BI** dashboard, one of the two final-presentation dashboards, from the ML outputs.

**Team tools:** the mid-presentation used Tableau, and the final uses Streamlit (Geethaamruth) and Power BI (Sai).

Status: ☑ done · ◐ partial / needs a team action · ☐ open. **Scope:** *Sai* = this dashboard · *Team* = covered by teammates.

## A. Final presentation: requirements (slides 4–6)

| # | Exact wording | Scope | How it is satisfied | Status / location |
|---|---|---|---|---|
| A1 | "Each group presents 2 interactive dashboards or web apps" | Sai + team | Power BI (this) + Streamlit | ☑ `NYC_Taxi_ML_PowerBI.pbip` / `.pbix` |
| A2 | "Two different tools, both covered in this course — e.g. Power BI, Plotly Dash, Streamlit" | Sai | Power BI Desktop | ☑ |
| A3 | "Neither may be the tool used in the mid-presentation" | Sai | The mid-presentation used Tableau | ☑ |
| A4 | "Presented by two members who did not present the mid-presentation dashboard" / "3 different presenters" | Team | **Sai must demo Power BI** (not Vamsi, not Geethaamruth) | ◐ team confirms the presenter; script in `docs/demo_script.md` |
| A5 | "Each dashboard must include and visualize machine learning results" | Sai | Every analysis page is ML output | ☑ pages Overview, Performance, Where & When, Explainability |
| A6 | "Must include at least 6 meaningful visualizations for ML results" | Sai + team | 17 ML visuals: model comparison, scorecard, subset F1, confusion matrix, threshold curve, PR, ROC, calibration, area map, area table, hour line, heatmap, importance, hour SHAP, area SHAP, rate-code ablation, imbalance comparison | ☑ |
| A7 | "Must provide interpretation and project-goal-related insights (not just metrics)" | Sai | Insight headline on every page, dynamic narratives, decision guidance | ☑ Overview "What this means", Performance "Decision guidance", `docs/report.md` §7 |
| A8 | "Presentation time: 12 mins; Q&A: 3 mins" | Team | Demo capped at ~2.5 min | ☑ `docs/demo_script.md` |
| A9 | "GitHub repository link: include it in your slides and make sure the link works" | Team | Link on the Home page; commit `powerbi_dashboard/` to the team repo | ◐ needs a commit by Sai's account |

## B. Final presentation rubric: 50 pts (slides 7–9)

| # | Criterion (pts) | Full-marks wording | How it is satisfied | Status |
|---|---|---|---|---|
| B1 | Dataset & Problem Complexity (10) | "≥50K rows AND ≥20 features, messy… Problem non-trivial" | Home recap: 47.2M → 11.5M trips, 19 → 27 columns, 11 cleaning rules | ☑ Home |
| B2 | ML Results & Insights (15) | "…including **feature importance and AI explainability**. ≥6 strong ML-related visuals. Insights clearly tied to project goals." | Explainability page: SHAP share, permutation importance, SHAP by hour and by area, ablations | ☑ Explainability |
| B3 | Interactive Dashboard Design (15) | "Professional design. ML results integrated. Smooth demo." | Custom theme, nav bar, what-if, field parameters, drill-through, tooltips, bookmarks, reset; every interaction tested in Desktop | ☑ (rehearse with the script) |
| B4 | Storytelling & Viz Quality (5) | "Clear narrative from data → insights → decisions" | Page order Q1→Q7; headline titles; decisions in the narratives | ☑ |
| B5 | Q&A (5) | "strong understanding of data, ML models, dashboards, and design decisions" | Q&A prep in the demo script | ☑ `docs/demo_script.md` |
| B6 | Submission of slides and dashboards (20) | "Submission of the presentation slides and interactive dashboards" | `.pbix` + `.pbip` + screenshots | ◐ upload to Canvas by 12/02 23:59 |

## C. Technical report rubric: parts that depend on this dashboard (slides 10–16)

| # | Criterion | Wording | How it is satisfied | Status |
|---|---|---|---|---|
| C1 | Report section 6 | "Screenshots of all 3 dashboards… How dashboard supports storytelling & decision-making." | Text and 7 screenshots ready to paste | ☑ `docs/report.md` §6–8, `docs/screenshots/` |
| C2 | Dashboard Design & Integration (10) | "integrate ML results and support storytelling… Design is clear, professional, and well justified." | Design rationale (chart choice, colour, layout, interactions) | ☑ `docs/report.md` §6 |
| C3 | ML Results & Explainability (15) | "At least 6 meaningful ML visuals… feature importance and model explainability." | Dashboard screenshots add to Member 1's 12 figures | ☑ |
| C4 | Appendix: contribution evidence | "Screenshots showing every member's contribution" | `CHANGELOG.md`; commit history once pushed | ◐ push to GitHub |
| C5 | References & AI use | "Cite datasets, libraries… AI Use Acknowledgement" | `docs/report.md` §11 | ☑ |
| C6 | Grading policy | "Visualizations must be meaningful and tied to the project's goals"; originality | Every visual maps to Q1–Q7; built only from the team's own outputs | ☑ |

## D. Self-imposed quality standards (from the build brief, *not* in the rubric)

| # | Standard | Status / location |
|---|---|---|
| D1 | Star schema, marked Date table, 1-to-many single-direction relationships | ☑ 7 dims, 11 facts, 20 relationships (`*.SemanticModel/definition/relationships.tmdl`) |
| D2 | Measures in `_Measures` with folders, descriptions, formats; no implicit measures | ☑ 107 measures, 9 folders (incl. 2 animated SVG measures) |
| D3 | Measures checked against pandas | ☑ 65/65 (`docs/measure_validation.md`) |
| D4 | Slicers (synced), field parameters (2), what-if, drill-down, drill-through + back, tooltip page, bookmarks toggle, reset, dynamic titles, conditional formatting, edited interactions, map | ☑ all tested in Desktop. Map = bubble map at GPS centroids (works offline). Not added: forecast/anomaly visuals, which don't fit a single-month test set. |
| D5 | Custom theme, 16:9, ≤ 8 data visuals per page, alt text, tab order | ☑ `StaticResources/RegisteredResources/NYCTaxiML_theme.json`; alt text on every visual |
| D6 | PBIP (TMDL + PBIR) + `.pbix` | ☑ PBIP; `NYC_Taxi_ML_PowerBI_final.pbix` exported |
| D9 | Chart anatomy on every visual (title, caption with data scope, axis titles with units, legend titles, colour keys) per Lecture 2 / Assignment 1 checklist | ☑ applied by `SPEC` in `scripts/build_report.py`, checked on screen |
| D8 | Visual polish: original artwork, animation, icons | ☑ animated hero GIF, banner, page icons, 2 animated data-driven SVGs (`scripts/make_assets.py`) |
| D7 | Performance | ☑ heaviest queries 20–80 ms |
