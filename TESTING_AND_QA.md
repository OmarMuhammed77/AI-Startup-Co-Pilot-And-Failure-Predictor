# Testing & Quality Assurance Report

## 1. Test Plan & Strategy
Testing verifies three layers of the **AI Startup Co-Pilot & Failure Predictor**:
1. **Unit & Data Pipeline Testing (`src/features.py`, `src/transformers.py`, `src/copilot.py`):** Verify missing-value handling, empty-string normalization, feature computation, and risk classification logic.
2. **Model Inference & TreeSHAP Testing (`src/predict.py`, `src/explain.py`):** Verify probability distributions sum to `1.0`, all outputs stay within `[0, 1]`, and TreeSHAP contributions are generated for all 4 classes.
3. **UI & Integration Testing (`app.py`, `pages/`):** Verify form validation, chronological date checks, filter edge cases, and graceful fallback when no LLM API key is configured.

---

## 2. Test Cases

| Test ID | Module / Page | Scenario | Input / Action | Expected Result | Status |
|---|---|---|---|---|---|
| **TC-01** | `src/features.py` | Empty & missing fields | `country_code=""`, `funding_total_usd=None`, `funding_rounds=0` | `country_code="UNKNOWN"`, `is_funding_missing=1`, `average_funding_per_round=NaN` | **Pass** |
| **TC-02** | `src/features.py` | Valid startup profile | `funding=3,000,000`, `rounds=3`, `Software\|Mobile\|SaaS`, valid dates | `primary_category="software"`, `number_of_categories=3`, `avg=1,000,000` | **Pass** |
| **TC-03** | `src/transformers.py` | Unseen category & country | `FrequencyEncoder` on unseen `"EGY"`, `TopCategoryFlags` on `"software\|ai"` | Unseen frequency maps to `0.0`; `"software"` flag = `1` | **Pass** |
| **TC-04** | `src/predict.py` | End-to-end prediction | Sample startup (`USA`, `$2.5M`, 2 rounds) | Dict of 4 classes (`acquired`, `closed`, `ipo`, `operating`) summing to `1.0` | **Pass** |
| **TC-05** | `src/explain.py` | TreeSHAP local explanation | `explain_startup(bundle, ...)` | Exact SHAP contributions & feature labels returned for each class | **Pass** |
| **TC-06** | `src/copilot.py` | Risk tier thresholds | `closed_score` = `0.45`, `0.25`, `0.10` | Returns `High Risk`, `Moderate Risk`, `Low Risk` respectively | **Pass** |
| **TC-07** | `app.py` | Invalid date chronology | `founded=2015-01-01`, `first_funding=2013-01-01` | Displays validation error and blocks invalid prediction | **Pass** |
| **TC-08** | `app.py` | Unknown dates / funding | Check `"Funding amount unknown"` and `"Dates unknown"` | Passes `None` cleanly; model predicts using missing indicators | **Pass** |
| **TC-09** | `app.py` | AI Co-Pilot without API key | Ask Co-Pilot question in `"Built-in (Offline)"` mode | Returns structured offline advisory response without error | **Pass** |
| **TC-10** | `1_Analytics_Dashboard.py` | Empty filter match | Select incompatible country + status combination | Displays `"No startups match the selected filters."` cleanly | **Pass** |

---

## 3. Automated Testing Instructions
Automated tests live in `tests/test_pipeline.py` and can be executed with either `unittest` or `pytest`:

```bash
python -m unittest discover -s tests -v
# or
pytest -v
```

---

## 4. Bug Reports & Resolutions Log

| Bug ID | Severity | Description | Root Cause | Resolution | Status |
|---|---|---|---|---|---|
| **BUG-01** | Medium | Clearing `Country code` or `Market Categories` in the Streamlit form passed `""` instead of `None`, causing `is_country_missing` to stay `0`. | `engineer_features()` only replaced `pd.NA` / `None`, not empty strings `""`, for `country_code` and `category_list`. | Normalized `""` to `pd.NA` in `src/features.py` and converted empty form inputs to `None` in `app.py`. | **Fixed** |
| **BUG-02** | Medium | Changing the TreeSHAP class dropdown or clicking `"Ask Co-Pilot"` caused prediction outputs to vanish on Streamlit rerun. | Prediction results were not stored in `st.session_state`. | Persisted `last_inputs` and `last_explanation` in `st.session_state` inside `app.py`. | **Fixed** |
| **BUG-03** | Low | Users could not skip unknown funding amounts or unknown dates in the prediction form. | `st.number_input` and `st.date_input` always emit non-null defaults. | Added `"Funding amount unknown"` and `"Dates unknown"` checkboxes in `app.py`. | **Fixed** |
| **BUG-04** | Low | Truncated mitigation text (`"Agre"`) in `documention.pdf` Section 5.1 Risk Table. | Editing truncation in original PDF export. | Completed full mitigation text in `docs/PROJECT_PLAN_AND_REQUIREMENTS_SUPPLEMENT.md`. | **Fixed** |
