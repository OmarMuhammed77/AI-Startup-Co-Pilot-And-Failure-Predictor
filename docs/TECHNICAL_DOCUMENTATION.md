# Technical Documentation

## 1. System Overview
The **AI Startup Co-Pilot & Failure Predictor** is a Python-based ML decision-support system built with **LightGBM**, **scikit-learn**, **Plotly**, and **Streamlit**.

---

## 2. Data & Feature Pipeline (`src/features.py` & `src/transformers.py`)

### 2.1 Raw Inputs (`RAW_COLUMNS`)
`category_list`, `funding_total_usd`, `country_code`, `state_code`, `region`, `city`, `funding_rounds`, `founded_at`, `first_funding_at`, `last_funding_at`.

### 2.2 Engineered Features (23 Total)
1. **Temporal features:** `founded_year`, `founded_month`, `first_funding_year`, `last_funding_year`, `time_to_first_funding` (days), `age_at_last_funding` (years), `funding_duration` (days). Negative intervals are coerced to `NaN`.
2. **Financial features:** `average_funding_per_round`, `has_multiple_funding_rounds`.
3. **Market category features:** `number_of_categories`, `has_multiple_categories`, `primary_category`.
4. **Missingness indicators:** `is_funding_missing`, `is_founded_date_missing`, `is_country_missing`, `is_category_missing`.
5. **Custom Pipeline Transformers (`src/transformers.py`):**
   - `FrequencyEncoder`: Encodes high-cardinality categorical columns (`country_code`, `state_code`, `region`, `city`, `primary_category`) by training-set relative frequency (unseen values map to `0.0`).
   - `TopCategoryFlags(top_n=40)`: Creates binary 0/1 flags for the top 40 market categories parsed from `category_list`.

---

## 3. Modeling & Evaluation (`Notebooks/03_multiclass_modeling.ipynb`)
- **Dataset split:** Duplicate rows (869) removed prior to stratified train/test split; 13,100 companies held out for testing.
- **Imbalance strategy:** `sqrt-balanced` class weights (`w_i = sqrt(N / (K * count_i))`), selected via 3-fold stratified CV across 8 candidate models.
- **Selected Model:** Tuned `LGBMClassifier` (`macro-F1 = 0.499`, `macro ROC-AUC = 0.845`, `balanced accuracy = 0.526`).
- **Temporal Bias Check:** Retraining without calendar-year columns lowers macro-F1 from `0.499` to `0.441`, documented transparently in the UI.

---

## 4. Explainability & Co-Pilot Modules
- **`src/explain.py` (`explain_startup`):** Transforms the raw row via the saved `ColumnTransformer` (`pre`) and invokes `clf.booster_.predict(X_t, pred_contrib=True)` to compute exact TreeSHAP values in log-odds space for all 4 classes without external C-extension dependency conflicts.
- **`src/copilot.py` (`generate_rule_based_advice`, `ask_llm_copilot`):** Combines probability scores and top TreeSHAP contributors into structured founder advice, with optional REST integration for Gemini (`gemini-2.5-flash`) or OpenAI (`gpt-4o-mini`).

---

## 5. Module API Summary
- `src.predict.load_model(path)` -> loads `.joblib` bundle (`model`, `label_encoder`, `class_names`, `feature_columns`).
- `src.predict.predict_startup(bundle, **kwargs)` -> returns `{class_name: float}`.
- `src.predict.predict_proba_df(bundle, raw_df)` -> batch DataFrame predictions.
- `src.explain.explain_startup(bundle, **kwargs)` -> returns probabilities, per-class TreeSHAP DataFrames, expected values, and engineered features.
- `src.copilot.generate_rule_based_advice(inputs, explanation)` -> returns risk tier, summary, drivers, and recommendations.
