# System Analysis & Design

**Project:** AI Startup Co-Pilot & Failure Predictor  
**Initiative:** DEPI (Digital Egypt Pioneers Initiative)

---

## 1. Problem Statement & Objectives
Early-stage startups face high failure rates driven by funding gaps, market timing, and sector dynamics. Founders, analysts, and investors often lack accessible, transparent tools that turn historical startup records into interpretable risk indicators.

**Objectives:**
1. Clean and engineer meaningful temporal, financial, and market features from historical Crunchbase startup data (`66,368` raw records).
2. Train and evaluate a multiclass classifier (`operating`, `closed`, `acquired`, `ipo`) that handles severe class imbalance (~79% `operating`).
3. Provide **exact local explainability** (TreeSHAP) and **natural-language decision support** (AI Co-Pilot).
4. Deliver an interactive, cloud-deployed Streamlit web application.

---

## 2. Use Case Diagram

```mermaid
flowchart LR
    Founder(["Startup Founder / Entrepreneur"])
    Analyst(["Business Analyst / Investor"])
    LLM(["External LLM API (Optional)"])

    subgraph System["AI Startup Co-Pilot & Failure Predictor"]
        UC1["Submit Startup Profile & Predict Risk"]
        UC2["Inspect TreeSHAP Feature Drivers"]
        UC3["Consult AI Co-Pilot Advisor & Q&A"]
        UC4["Filter & Explore Historical Analytics"]
        UC5["Review Model Metrics & Bias Analysis"]
    end

    Founder --> UC1
    Founder --> UC2
    Founder --> UC3
    Analyst --> UC1
    Analyst --> UC4
    Analyst --> UC5
    UC3 -.->|"Optional API Call"| LLM
```

---

## 3. Software Architecture

The system follows a **Modular Layered Architecture** separating presentation (Streamlit), domain/ML inference (`src/`), and persisted data/model artifacts (`data/`, `models/`):

```mermaid
flowchart TB
    User["End User (Browser)"]
    subgraph UI["Presentation Layer (Streamlit Multipage App)"]
        P0["app.py: Predictor, TreeSHAP & AI Co-Pilot"]
        P1["pages/1_Analytics_Dashboard.py: EDA & Market Filters"]
        P2["pages/2_Model_Performance.py: Benchmarks & Bias"]
    end

    subgraph Domain["Application & ML Inference Layer (src/)"]
        Feat["features.py: 23 Engineered Features"]
        Trans["transformers.py: FrequencyEncoder & TopCategoryFlags"]
        Pred["predict.py: Model Loader & Inference"]
        Exp["explain.py: LightGBM Native TreeSHAP"]
        Cop["copilot.py: Rule-Based + Optional LLM Advisor"]
    end

    subgraph Storage["Data & Artifact Layer"]
        Model[("startup_status_multiclass_lgbm.joblib")]
        CSV[("big_startup_secsees_dataset.csv")]
    end

    ExtLLM["Gemini / OpenAI API (Optional)"]

    User <--> UI
    P0 --> Pred
    P0 --> Exp
    P0 --> Cop
    P1 --> CSV
    Pred --> Feat
    Exp --> Feat
    Feat --> Trans
    Pred --> Model
    Exp --> Model
    Cop -.->|"If API Key Provided"| ExtLLM
```

---

## 4. Data Modeling & Schema

### 4.1 Raw Dataset Entity (`big_startup_secsees_dataset.csv`)
Although the application runs over a flat CSV snapshot rather than a relational database, its logical schema is modeled below:

```mermaid
erDiagram
    RAW_STARTUP {
        string permalink PK
        string name
        string homepage_url
        string category_list
        float funding_total_usd
        string status "Target: operating|closed|acquired|ipo"
        string country_code
        string state_code
        string region
        string city
        int funding_rounds
        date founded_at
        date first_funding_at
        date last_funding_at
    }
    ENGINEERED_FEATURES {
        int founded_year
        int founded_month
        int first_funding_year
        int last_funding_year
        float time_to_first_funding
        float age_at_last_funding
        float funding_duration
        float average_funding_per_round
        int has_multiple_funding_rounds
        int number_of_categories
        int has_multiple_categories
        string primary_category
        int is_funding_missing
        int is_founded_date_missing
        int is_country_missing
        int is_category_missing
    }
    RAW_STARTUP ||--|| ENGINEERED_FEATURES : "transformed into"
```

### 4.2 Serialized Model Bundle (`startup_status_multiclass_lgbm.joblib`)
- `model`: scikit-learn `Pipeline(pre=ColumnTransformer, clf=LGBMClassifier)`
- `label_encoder`: `LabelEncoder` mapping `['acquired', 'closed', 'ipo', 'operating']`
- `class_names`: List of target labels
- `feature_columns`: Exact ordered list of the 23 input features expected by the pipeline

---

## 5. Data Flow & System Behavior

### 5.1 Data Flow Diagram (DFD Level 0 & Level 1)

```mermaid
flowchart LR
    User(["User"]) -->|"Startup Profile Inputs"| P1["1.0 Input Validation & Cleaning"]
    P1 -->|"Normalized Raw Row"| P2["2.0 Feature Engineering (23 Features)"]
    P2 -->|"Feature Matrix"| P3["3.0 LightGBM Inference & TreeSHAP"]
    Model[("D1: Saved LGBM Bundle")] --> P3
    P3 -->|"Probabilities + SHAP Values"| P4["4.0 AI Co-Pilot & Visualization"]
    P4 -->|"Risk Dashboard & Advice"| User
```

### 5.2 Sequence Diagram (Prediction + TreeSHAP + AI Co-Pilot)

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Streamlit)
    participant Exp as src/explain.py
    participant Feat as src/features.py
    participant LGBM as LightGBM Pipeline
    participant Cop as src/copilot.py

    User->>UI: Enter startup profile & click Analyze
    UI->>UI: Validate chronological dates & clean empty strings
    UI->>Exp: explain_startup(bundle, **raw_inputs)
    Exp->>Feat: engineer_features(raw_df)
    Feat-->>Exp: 23 engineered features
    Exp->>LGBM: pre.transform(feats) & predict_proba + pred_contrib=True
    LGBM-->>Exp: Probabilities + Exact TreeSHAP matrix
    Exp-->>UI: {probabilities, shap_by_class, engineered_features}
    UI->>Cop: generate_rule_based_advice(inputs, explanation)
    Cop-->>UI: Risk tier, drivers & strategic recommendations
    UI-->>User: Render KPIs, Probability Chart, SHAP Chart & Co-Pilot
```

### 5.3 Activity Diagram (User Prediction Workflow)

```mermaid
flowchart TD
    Start([Start]) --> Input[Enter Startup Details]
    Input --> CheckDate{Dates provided & chronological?}
    CheckDate -- No --> Err[Show Validation Error] --> Input
    CheckDate -- Yes --> Eng[Run Feature Engineering]
    Eng --> Predict[Compute LightGBM Probabilities & TreeSHAP]
    Predict --> Display[Display Risk Metrics, SHAP Chart & Offline Co-Pilot]
    Display --> AskQ{User asks Co-Pilot question?}
    AskQ -- No --> End([End])
    AskQ -- Yes --> HasKey{LLM API Key Configured?}
    HasKey -- Yes --> CallLLM[Query Gemini / OpenAI API] --> ShowAns[Display Answer]
    HasKey -- No --> Fallback[Generate Rule-Based Answer] --> ShowAns
```

### 5.4 State Diagram (Prediction Session Lifecycle)

```mermaid
stateDiagram-v2
    [*] --> Idle: App Loaded & Model Cached
    Idle --> Validating: Submit Form
    Validating --> ValidationError: Invalid Date Order
    ValidationError --> Idle: User Corrects Input
    Validating --> Predicting: Valid Inputs
    Predicting --> ResultsDisplayed: Probabilities & TreeSHAP Computed
    ResultsDisplayed --> ConsultingCoPilot: User Asks Question
    ConsultingCoPilot --> ResultsDisplayed: Answer Rendered
    ResultsDisplayed --> Validating: Re-submit Updated Profile
```

### 5.5 Class Diagram (`src/` Modules)

```mermaid
classDiagram
    class FrequencyEncoder {
        +list cols_
        +dict maps_
        +fit(X, y)
        +transform(X)
        +get_feature_names_out()
    }
    class TopCategoryFlags {
        +int top_n
        +list top_
        +fit(X, y)
        +transform(X)
        +get_feature_names_out()
    }
    class PredictModule {
        +load_model(path) dict
        +predict_proba_df(bundle, raw) DataFrame
        +predict_startup(bundle, ...) dict
    }
    class ExplainModule {
        +format_feature_name(raw_name) str
        +explain_startup(bundle, ...) dict
    }
    class CoPilotModule {
        +classify_failure_risk(closed_score) tuple
        +generate_rule_based_advice(inputs, explanation) dict
        +ask_llm_copilot(provider, api_key, question, ...) str
    }
    PredictModule ..> FrequencyEncoder : loads via joblib
    PredictModule ..> TopCategoryFlags : loads via joblib
    ExplainModule ..> FrequencyEncoder : transforms via pipeline
    CoPilotModule ..> ExplainModule : consumes SHAP drivers
```

---

## 6. UI/UX Design & Prototyping

### 6.1 Visual Guidelines (`.streamlit/config.toml`)
- **Theme:** Executive Dark Slate (`backgroundColor: #0F172A`, `secondaryBackgroundColor: #1E293B`)
- **Primary Accent:** Cyan-Blue (`#38BDF8`), **Text:** High-contrast Slate White (`#F8FAFC`)
- **Semantic Status Colors:** Operating (`#22C55E` Green), Closed (`#EF4444` Red), Acquired (`#3B82F6` Blue), IPO (`#A855F7` Purple)
- **Typography:** Sans-serif with clear metric hierarchy and responsive wide layout

### 6.2 Wireframe Overview
```text
+-----------------------------------------------------------------------+
| Sidebar: Navigation (Predictor | Analytics | Model Performance)       |
|          + AI Co-Pilot LLM Settings + Model Summary Card              |
+-----------------------------------------------------------------------+
| [Header] AI Startup Co-Pilot & Failure Predictor                      |
| +-------------------+ +-------------------+ +-----------------------+ |
| | Market & Funding  | | Location Fields   | | Founding & Funding    | |
| | Inputs            | | (Country/City)    | | Date Pickers + Skip   | |
| +-------------------+ +-------------------+ +-----------------------+ |
| [ Button: Analyze & Predict Startup Risk ]                            |
+-----------------------------------------------------------------------+
| [KPI Row] Predicted | Failure Risk | Operating | Acquired | IPO       |
| [Bar Chart: Outcome Indicator Scores]                                 |
| [TreeSHAP Diverging Bar Chart + Class Selector + Details Table]       |
| [AI Co-Pilot Advisor: Assessment, Drivers, Recommendations & Q&A]     |
+-----------------------------------------------------------------------+
```

---

## 7. System Deployment & Integration

### 7.1 Component & Deployment Diagram

```mermaid
flowchart LR
    Dev["Developer / GitHub Repo"] -->|"Git Push (main)"| Cloud["Streamlit Community Cloud Container"]
    subgraph Cloud["Runtime Environment (Python 3.13)"]
        App["Streamlit Server (app.py + pages/)"]
        Model["Cached LGBM Joblib Bundle"]
        Data["Cached CSV Dataset"]
        App --- Model
        App --- Data
    end
    Browser(["End User Browser"]) <-->|"HTTPS"| App
    App -.->|"HTTPS REST (Optional)"| LLM["Gemini / OpenAI API"]
```

### 7.2 Deployment Strategy
- **Hosting:** Streamlit Community Cloud connected directly to the GitHub `main` branch for automatic redeployment on push.
- **Caching:** `@st.cache_resource` caches the LightGBM bundle across sessions; `@st.cache_data` caches the CSV dataset.
- **Dependency Pinning:** Core ML packages (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `joblib`) are pinned in `requirements.txt` to preserve pickle compatibility.
