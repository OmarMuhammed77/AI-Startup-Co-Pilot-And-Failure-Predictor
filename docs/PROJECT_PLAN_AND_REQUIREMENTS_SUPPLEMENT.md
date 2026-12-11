# Project Planning & Requirements Supplement

This document completes the remaining items from Sections 1 and 3 of the DEPI Project Documentation Guidelines alongside `documention.pdf`.

---

## 1. Project Timeline (Gantt Chart)

```mermaid
gantt
    title AI Startup Co-Pilot & Failure Predictor — 4-Week Schedule
    dateFormat  YYYY-MM-DD
    section Phase 1-2: Planning & Data
    Project Proposal & Scope          :done, p1, 2026-11-13, 4d
    Dataset Collection & Preprocessing :done, p2, 2026-11-15, 5d
    section Phase 3: EDA
    Exploratory Data Analysis (EDA)   :done, p3, 2026-11-20, 5d
    section Phase 4-5: ML & Explainability
    Feature Engineering & Modeling    :done, p4, 2026-11-24, 7d
    Evaluation, Tuning & TreeSHAP     :done, p5, 2026-11-29, 5d
    section Phase 6-8: App, QA & Delivery
    Streamlit App & AI Co-Pilot       :done, p6, 2026-12-03, 6d
    Testing, QA & Documentation       :done, p7, 2026-12-08, 3d
    Final Presentation & Infographic  :active, p8, 2026-12-10, 2d
```

---

## 2. Project Key Performance Indicators (KPIs)

| Category | KPI | Target | Measured / Current Status |
|---|---|---|---|
| **Predictive Quality** | Macro ROC-AUC (OvR) on held-out test set | ≥ 0.80 | **0.845** (Achieved) |
| **Predictive Quality** | Macro-F1 vs. Majority Baseline | > 2× baseline (0.222) | **0.499** (2.25× baseline) |
| **Explainability** | Local explanation availability | 100% of predictions | **100%** via native LightGBM TreeSHAP |
| **Performance** | Single-startup prediction + SHAP latency | < 1.5 seconds | **< 0.3 seconds** |
| **Reliability** | Automated unit & pipeline test pass rate | 100% pass | Covered in `tests/test_pipeline.py` |
| **Availability** | Public cloud deployment uptime | Accessible via live URL | Live on Streamlit Community Cloud |

---

## 3. Completed Risk Mitigation Entry (Correction to `documention.pdf` Section 5.1)

In `documention.pdf` (page 7), the final row of the Risk Identification table was truncated. The complete entry is:

| Risk | Potential Impact | Mitigation Strategy |
|---|---|---|
| **Dashboard Integration Problems** | Model outputs, custom transformers, or data visualizations may fail to load or integrate into the final application. | Agree on a strict input/output contract (`MODEL_USAGE.md` and `src/predict.py`), isolate custom scikit-learn transformers in `src/transformers.py`, pin library versions in `requirements.txt`, and verify end-to-end integration via automated tests before deployment. |

---

## 4. User Stories & Use Cases

| ID | Actor | User Story | Acceptance Criteria |
|---|---|---|---|
| **US-01** | **Startup Founder** | As a startup founder, I want to enter my funding, market category, and timeline details so that I can see my risk indicators across outcomes (`operating`, `closed`, `acquired`, `ipo`). | Form validates dates, handles unknown optional fields gracefully, and displays 4 outcome indicator scores and risk tier. |
| **US-02** | **Startup Founder** | As a startup founder, I want to see which specific features increase or reduce my failure risk so that I understand what drives the prediction. | Exact TreeSHAP diverging bar chart and detailed contribution table render for any selected outcome class. |
| **US-03** | **Entrepreneur** | As an entrepreneur, I want an AI Co-Pilot summary and recommendations based on my startup's profile so that I can translate data insights into action. | Built-in Co-Pilot generates executive assessment, risk/protective drivers, and strategic recommendations (with optional Gemini/OpenAI Q&A). |
| **US-04** | **Business Analyst** | As a business analyst, I want to filter historical startups by country, status, and founding year so that I can explore funding and market trends. | Analytics Dashboard dynamically updates KPI cards, pie/bar/box/line charts, and raw data preview without errors. |
| **US-05** | **Investor / Reviewer** | As an investor or technical reviewer, I want to inspect model comparison metrics, per-class F1 scores, and temporal bias analysis so that I know the model's strengths and limits. | Model Performance page clearly presents 8-model CV comparison, per-class precision/recall/F1, permutation importance, and temporal bias warning. |
