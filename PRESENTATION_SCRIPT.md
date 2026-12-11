# Presentation Script & Defense Q&A Guide

Use this guide alongside `docs/presentation_slides.html` (open in Chrome/Edge -> press `F11` for fullscreen, or `Ctrl+P` -> Save as PDF).

---

## Slide-by-Slide Talking Points (8–10 Minutes)

### Slide 1: Title
- Introduce the project: **AI Startup Co-Pilot & Failure Predictor**.
- Explain the goal: turning historical Crunchbase startup records into interpretable risk indicators, exact **TreeSHAP** explanations, and actionable **AI Co-Pilot** recommendations.

### Slide 2: Problem Statement & Target Users
- Startups operate under high uncertainty; failure rates are driven by capital runway, funding cadence, and market positioning.
- Target users: Startup Founders, Entrepreneurs, Business Analysts, and Investors (as an evidence-based decision-support tool, not a crystal ball).

### Slide 3: Dataset & Exploratory Insights
- **66,368** Crunchbase startup records (~2015 snapshot), 14 raw columns.
- Severe class imbalance: ~79% `operating`, with `acquired`, `closed`, and `ipo` as minority classes.
- Key pattern: Acquired and IPO startups consistently raise more total funding and complete multiple funding rounds compared to closed startups.

### Slide 4: Feature Engineering & Leakage-Free Pipeline
- Removed **869 duplicates** before splitting to avoid inflating test scores.
- Engineered **23 features**: temporal intervals (`time_to_first_funding`, `age_at_last_funding`, `funding_duration`), financial ratios (`average_funding_per_round`), category richness (`number_of_categories`, `primary_category`), and explicit **missingness indicators** (`is_funding_missing`, etc.).
- Custom scikit-learn transformers (`FrequencyEncoder`, `TopCategoryFlags`) fit strictly inside CV training folds — **zero data leakage**.

### Slide 5: Model Selection & Imbalance Strategy
- Tested **8 models** using 3-fold stratified CV on **Macro-F1** (because accuracy is misleading on 79% imbalanced data).
- Key insight: Full inverse-frequency weights over-predicted rare classes; no weights ignored them. **`sqrt-balanced` weights** hit the sweet spot (`0.489` -> `0.4966` tuned).

### Slide 6: Final Test Results & Scientific Honesty
- Held-out test set (**13,100 startups**): **Macro-F1 = 0.499** (vs `0.222` dummy baseline), **Macro ROC-AUC = 0.845**, **Accuracy = 76.7%**.
- **Temporal Bias Sanity Check:** Dropping calendar-year columns lowers Macro-F1 from `0.499` to `0.441`. We explicitly disclose this and frame outputs as uncalibrated historical risk indicators.

### Slide 7: Explainability (TreeSHAP) & AI Co-Pilot Architecture
- Global Permutation Importance shows `last_funding_year`, `funding_total_usd`, and `first_funding_year` lead overall.
- **Exact Local TreeSHAP (`pred_contrib=True`)** explains *each individual startup's* prediction in real time.
- **AI Startup Co-Pilot** translates scores + SHAP drivers into executive risk tiers (`Low`, `Moderate`, `High`) and founder recommendations (offline rule engine + optional Gemini/OpenAI Q&A).

### Slide 8: Live Application & Engineering Quality
- 3-page dark-themed **Streamlit + Plotly** web app deployed live on **Streamlit Community Cloud**.
- Modular `src/` codebase (`features`, `transformers`, `predict`, `explain`, `copilot`) backed by automated unit tests (`tests/test_pipeline.py`) and complete DEPI documentation.

### Slide 9: Limitations & Future Work
- Enrich with investor quality, founder background, headcount, and round-stage data (Seed vs. Series A).
- Apply time-based train/test split and probability calibration (`CalibratedClassifierCV`).

---

## Likely Judge Questions & Strong Answers

1. **Why is Macro-F1 `0.50` instead of `0.90`?**
   - "Because 79% of the dataset is `operating`, and `closed` vs `operating` vs `acquired` overlap heavily when you only have funding totals and dates (no revenue, burn rate, or team data). A dummy model gets 79% accuracy but `0.22` Macro-F1; our tuned LightGBM more than doubles Macro-F1 to `0.50` with `0.85` ROC-AUC."
2. **Why `sqrt-balanced` weights instead of SMOTE or standard `balanced`?**
   - "Standard balanced weights aggressively over-predict rare classes (`ipo`, `closed`), hurting precision. `sqrt` softening balances minority-class recall without flooding predictions with false positives, giving the highest CV Macro-F1 (`0.497`)."
3. **Why use LightGBM `pred_contrib=True` for SHAP?**
   - "It computes exact TreeSHAP values directly inside LightGBM's C++ engine in milliseconds with zero C-extension conflicts on Python 3.13 / Streamlit Cloud."
4. **How did you prevent data leakage?**
   - "Duplicates were dropped before the stratified split, and `FrequencyEncoder` and `TopCategoryFlags` are encapsulated inside the scikit-learn `Pipeline`, so they fit strictly on training folds."
