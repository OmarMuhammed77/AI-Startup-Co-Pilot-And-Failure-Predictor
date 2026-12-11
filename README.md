# AI Startup Co-Pilot & Failure Predictor

An AI-powered decision-support platform that analyzes historical startup data, predicts startup outcome indicators (`operating`, `closed`, `acquired`, `ipo`), explains individual predictions with **TreeSHAP**, and delivers actionable recommendations through an interactive **Streamlit** dashboard and **AI Co-Pilot**.

**Live Demo:** [AI Startup Co-Pilot & Failure Predictor (Streamlit Cloud)](https://ai-startup-co-pilot-and-failure-predictor-ssgpgpddcz9ysmctvwkf.streamlit.app/)

---

## Key Features
- **Startup Outcome & Failure Risk Predictor (`app.py`):** Predicts outcome indicator scores using a tuned LightGBM multiclass pipeline (`src/predict.py`).
- **Exact TreeSHAP Explainability (`src/explain.py`):** Computes per-startup feature contributions (log-odds) using LightGBM's native TreeSHAP (`pred_contrib=True`) so users see *why* a startup received its risk score.
- **AI Startup Co-Pilot (`src/copilot.py`):** Translates model scores and TreeSHAP drivers into founder/analyst recommendations (works offline via built-in analytical engine, with optional Gemini or OpenAI Q&A integration).
- **Interactive Analytics Dashboard (`pages/1_Analytics_Dashboard.py`):** Filter historical Crunchbase (~2015) startups by status, country, and founding year with KPI cards and Plotly visualizations.
- **Model Performance & Bias Transparency (`pages/2_Model_Performance.py`):** Compares 8 baseline/tuned models, per-class metrics, global permutation importance, class imbalance, and temporal bias evaluation.

---

## Model Summary
- **Model:** Tuned LightGBM with `sqrt-balanced` class weights (`models/startup_status_multiclass_lgbm.joblib`)
- **Held-out Test Performance (13,100 startups):**
  - Macro-F1: **0.499** (Dummy baseline: **0.222**)
  - Macro ROC-AUC (OvR): **0.845**
  - Accuracy: **76.7%** | Balanced Accuracy: **52.6%**
- **Important Caveat:** The dataset is a ~2015 Crunchbase snapshot. Model scores are uncalibrated risk indicators and reflect historical patterns rather than guaranteed future outcomes.

---

## System Requirements
- **Python:** 3.11 – 3.13
- **RAM:** 4 GB minimum (8 GB recommended)
- **OS:** Windows / macOS / Linux

---

## Installation & Execution Guide

1. **Clone the repository and navigate to the project root:**
   ```bash
   git clone <repository-url>
   cd AI-Startup-Co-Pilot-And-Failure-Predictor-main
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit Web Application:**
   ```bash
   streamlit run app.py
   ```
   The app opens locally at `http://localhost:8501`.

4. **(Optional) Enable Live LLM Q&A in the Co-Pilot:**
   Set `GEMINI_API_KEY` or `OPENAI_API_KEY` as an environment variable (or enter it in the app sidebar). Without a key, the built-in offline Co-Pilot operates automatically.

5. **Run Automated Tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

6. **Notebook Execution Order (for full reproduction):**
   `Notebooks/01_EDA.ipynb` -> `Notebooks/02_data_cleaning_and_preprocessing.ipynb` -> `Notebooks/03_multiclass_modeling.ipynb`

---

## Project Structure
```text
├── app.py                              # Main predictor, TreeSHAP & AI Co-Pilot page
├── pages/
│   ├── 1_Analytics_Dashboard.py        # Interactive EDA & market analytics
│   └── 2_Model_Performance.py          # Model comparison, metrics & bias analysis
├── src/
│   ├── features.py                     # Raw-to-23 feature engineering pipeline
│   ├── transformers.py                 # FrequencyEncoder & TopCategoryFlags
│   ├── predict.py                      # Model loading & prediction helpers
│   ├── explain.py                      # Exact TreeSHAP local explanations
│   └── copilot.py                      # Rule-based & optional LLM Co-Pilot
├── models/
│   └── startup_status_multiclass_lgbm.joblib
├── data/
│   └── big_startup_secsees_dataset.csv
├── Notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_data_cleaning_and_preprocessing.ipynb
│   └── 03_multiclass_modeling.ipynb
├── tests/
│   └── test_pipeline.py                # Unit & integration tests
├── docs/                               # Architecture, QA, User Manual & DEPI docs
├── MODEL_USAGE.md
├── documention.pdf
└── requirements.txt
```
