# User Manual — AI Startup Co-Pilot & Failure Predictor

Welcome to the **AI Startup Co-Pilot & Failure Predictor** web application. This guide explains how founders, analysts, and investors can use the platform.

---

## 1. Accessing the Application
- **Live Cloud App:** [Open Streamlit Cloud Deployment](https://ai-startup-co-pilot-and-failure-predictor-ssgpgpddcz9ysmctvwkf.streamlit.app/)
- **Local Execution:** Run `streamlit run app.py` from the project root and open `http://localhost:8501`.

---

## 2. Page 1: Startup Predictor, TreeSHAP & AI Co-Pilot (`app.py`)

### Step 1 — Enter Startup Profile
Fill in the 3-column form:
- **Market & Funding:** Enter `|`-separated categories (e.g., `Software|Mobile`), total funding in USD, and number of funding rounds. Check **"Funding amount unknown"** if not available.
- **Location:** Enter the 3-letter country code (e.g., `USA`, `GBR`, `EGY`) and optional state, region, or city.
- **Timeline:** Select Founded Date, First Funding Date, and Last Funding Date (or check **"Dates unknown"** to skip).

Click **🔍 Analyze & Predict Startup Risk**.

### Step 2 — Read Outcome Indicators
- Review the **Predicted Status** (`OPERATING`, `ACQUIRED`, `CLOSED`, or `IPO`), the **Failure Risk (`closed`)** score with its risk tier (`🟢 Low`, `🟠 Moderate`, `🔴 High`), and the interactive bar chart.
- *Note:* Scores are historical pattern indicators (~2015 Crunchbase snapshot), not guaranteed forecasts.

### Step 3 — Inspect TreeSHAP Explainability
- Use the dropdown under **Section 3** to select any outcome class (default: `CLOSED`).
- Bars pointing **right (+)** push the model toward that outcome; bars pointing **left (-)** push the model away from it.
- Expand **Inspect Detailed TreeSHAP Values** to view exact log-odds contributions.

### Step 4 — Consult the AI Startup Co-Pilot
- **Section 4** automatically displays an Executive Assessment, Top Risk Drivers, Top Protective Signals, and Strategic Recommendations.
- Type a question in **Ask the AI Co-Pilot** and click **Ask Co-Pilot**.
- *(Optional)* Select **Gemini** or **OpenAI** in the left sidebar and enter an API key for open-ended LLM answers.

---

## 3. Page 2: Analytics Dashboard (`1_Analytics_Dashboard`)
- Use the **left sidebar** to filter historical startups by **Startup Status**, **Country**, and **Founded Year Range (1990–2015)**.
- Explore the 4 KPI cards, Status Distribution donut chart, Top 10 Countries, Funding Distribution boxplots, Founding Year trends, Top 15 Categories, and raw dataset preview.

---

## 4. Page 3: Model Performance (`2_Model_Performance`)
- Inspect test-set metrics (`Macro-F1: 0.499`, `Macro ROC-AUC: 0.845`, `Accuracy: 76.7%`).
- Compare all 8 evaluated models (from Dummy baseline to Tuned LightGBM).
- Review per-class Precision/Recall/F1, Global Permutation Feature Importance, Class Imbalance distribution, and the Temporal Bias experiment.
