# 🚀 AI Startup Co-Pilot & Failure Predictor

An AI-powered machine learning platform designed to analyze startup data, predict startup status, and provide data-driven insights through interactive dashboards.

## 🌐 Live Demo

**[Launch the Streamlit Application](https://ai-startup-co-pilot-and-failure-predictor-ssgpgpddcz9ysmctvwkf.streamlit.app/)**

## 📌 Project Overview

Startups face significant uncertainty when making business and investment decisions. This project leverages historical startup data and machine learning to identify patterns associated with different startup outcomes.

The system uses multiclass classification to predict four possible startup statuses:

| Status | Description |
|---|---|
| 🟢 Operating | The startup is still operating. |
| 🔴 Closed | The startup has ceased operations. |
| 🔵 Acquired | The startup has been acquired by another company. |
| 🟣 IPO | The startup has gone public. |

## ✨ Key Features

### 🔮 Startup Status Predictor

- Interactive startup information form.
- Real-time predictions using a trained LightGBM model.
- Prediction scores for all four startup statuses.
- Automatic feature engineering and preprocessing.
- Input validation and error handling.

### 📊 Analytics Dashboard

- Startup status distribution.
- Interactive country and status filters.
- Funding analysis and distribution.
- Top countries and market categories.
- Startup founding trends.
- Interactive dataset exploration.

### 📈 Model Performance Dashboard

- Model evaluation metrics.
- Machine learning model comparison.
- Per-class precision, recall, and F1-score.
- Permutation feature importance.
- Class imbalance analysis.
- Temporal bias analysis.

## 🧠 Machine Learning Pipeline

The project follows an end-to-end machine learning workflow:

```text
Raw Startup Dataset
        |
Exploratory Data Analysis
        |
Data Cleaning & Preprocessing
        |
Feature Engineering
        |
Stratified Train-Test Split
        |
Model Training & Comparison
        |
Hyperparameter Tuning
        |
Model Evaluation
        |
Model Serialization
        |
Streamlit Deployment
```

## ⚙️ Data Preprocessing & Feature Engineering

The preprocessing pipeline includes:

- Missing value handling.
- Date parsing and validation.
- Categorical data normalization.
- Frequency encoding.
- Market category encoding.
- Funding-related feature extraction.
- Missing value indicators.
- Class imbalance handling.

The model uses 23 input features before its internal preprocessing transformations.

Engineered features include:

- Time to first funding.
- Average funding per round.
- Funding duration.
- Age at last funding.
- Number of market categories.
- Multiple funding round indicators.

## 🤖 Model Development

Several machine learning algorithms were evaluated using 3-fold stratified cross-validation.

| Model | CV Macro F1-score |
|---|---:|
| Dummy Classifier | 0.222 |
| Logistic Regression | 0.375 |
| Random Forest | 0.486 |
| HistGradientBoosting | 0.429 |
| LightGBM — No Weights | 0.404 |
| LightGBM — Balanced | 0.449 |
| LightGBM — Sqrt Balanced | 0.489 |
| **Tuned LightGBM** | **0.497** |

The final model was selected based on Macro F1-score rather than accuracy alone due to the imbalanced class distribution.

### Class Imbalance Handling

The selected LightGBM model uses square-root balanced class weights to improve minority-class performance while maintaining overall predictive performance.

Hyperparameter optimization was performed using `RandomizedSearchCV`.

## 📊 Final Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 76.7% |
| Macro F1-score | 0.499 |
| Balanced Accuracy | 52.6% |
| Macro ROC-AUC | 0.845 |

### Per-Class Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Acquired | 0.374 | 0.515 | 0.434 |
| Closed | 0.364 | 0.330 | 0.346 |
| IPO | 0.300 | 0.405 | 0.345 |
| Operating | 0.889 | 0.854 | 0.872 |

The selected model improves Macro F1-score from approximately 0.22 for the baseline classifier to 0.50 on the held-out test set.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning and preprocessing |
| LightGBM | Multiclass classification |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Web application and dashboards |
| Joblib | Model serialization |
| Jupyter Notebook | Experimentation and analysis |
| Git & GitHub | Version control |

## 📂 Project Structure

```text
AI-Startup-Co-Pilot-And-Failure-Predictor/
│
├── .streamlit/
│   └── config.toml
│
├── Notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_data_cleaning_and_preprocessing.ipynb
│   └── 03_multiclass_modeling.ipynb
│
├── data/
│   └── big_startup_secsees_dataset.csv
│
├── models/
│   └── startup_status_multiclass_lgbm.joblib
│
├── pages/
│   ├── 1_Analytics_Dashboard.py
│   └── 2_Model_Performance.py
│
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── predict.py
│   └── transformers.py
│
├── app.py
├── requirements.txt
├── MODEL_USAGE.md
├── documention.pdf
├── .gitignore
└── README.md
```

## 💻 Installation & Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/OmarMuhammed77/AI-Startup-Co-Pilot-And-Failure-Predictor.git
```

### 2. Navigate to the project directory

```bash
cd AI-Startup-Co-Pilot-And-Failure-Predictor
```

### 3. Create a virtual environment (optional)

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will be available locally at:

```text
http://localhost:8501
```

The trained model is included in the repository, so retraining is not required to launch the application.

## 📓 Notebooks

| Notebook | Description |
|---|---|
| 01 — EDA | Dataset exploration, statistical analysis, and visualization. |
| 02 — Data Cleaning & Preprocessing | Data preparation and feature engineering experiments. |
| 03 — Multiclass Modeling | Model-specific preprocessing, training, comparison, tuning, evaluation, and serialization. |

## ⚠️ Limitations

- The dataset represents a historical startup snapshot from approximately 2015.
- The class distribution is imbalanced.
- Minority classes are more difficult to predict.
- Calendar-year features may introduce temporal bias.
- Model scores are not calibrated probabilities.
- Historical test performance does not guarantee accurate predictions for modern or future startups.

This project is intended for educational and analytical purposes and should not be used as the sole basis for business or investment decisions.

## 🔮 Future Improvements

- Incorporate more recent startup datasets.
- Improve minority-class prediction performance.
- Implement temporal validation.
- Add SHAP-based individual prediction explanations.
- Introduce probability calibration.
- Support batch predictions through CSV uploads.
- Generate personalized startup risk insights.
- Add downloadable startup analysis reports.
- Automate model evaluation and monitoring.

## 📚 Documentation

- [Model Usage Guide](MODEL_USAGE.md)
- [Project Documentation](documention.pdf)

## 👨‍💻 Contributors

Developed as an academic machine learning project.

Special thanks to all team members who contributed to data analysis, preprocessing, model development, documentation, and deployment.

---

⭐ If you find this project useful, consider giving the repository a star!
