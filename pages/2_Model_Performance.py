
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Model Performance",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Model Performance Dashboard")

st.caption(
    "Recorded evaluation results from the multiclass modeling notebook."
)

st.info("Selected Model: Tuned LightGBM (sqrt-balanced)")

# ===========================
# Evaluation Metrics
# ===========================

c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "76.7%")
c2.metric("Macro F1-score", "0.499")
c3.metric("Balanced Accuracy", "52.6%")
c4.metric("Macro ROC-AUC", "0.845")

st.divider()

# ===========================
# Model Comparison
# ===========================

st.subheader("Model Comparison")

comparison = pd.DataFrame({
    "Model": [
        "Dummy Classifier",
        "Logistic Regression",
        "Random Forest",
        "HistGradientBoosting",
        "LightGBM - No Weights",
        "LightGBM - Balanced",
        "LightGBM - Sqrt Balanced",
        "Tuned LightGBM"
    ],
    "Macro F1": [
        0.222,
        0.375,
        0.486,
        0.429,
        0.404,
        0.449,
        0.489,
        0.4966
    ]
})

comparison = comparison.sort_values("Macro F1")

fig = px.bar(
    comparison,
    x="Macro F1",
    y="Model",
    orientation="h",
    color="Macro F1",
    text_auto=".3f",
    color_continuous_scale="Teal"
)

fig.update_layout(
    xaxis_title="Cross-Validation Macro F1-score"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Models were compared using 3-fold stratified cross-validation."
)

# ===========================
# Classification Report
# ===========================

st.subheader("Per-Class Performance")

report = pd.DataFrame({
    "Class": [
        "Acquired",
        "Closed",
        "IPO",
        "Operating"
    ],
    "Precision": [0.374, 0.364, 0.300, 0.889],
    "Recall": [0.515, 0.330, 0.405, 0.854],
    "F1-score": [0.434, 0.346, 0.345, 0.872],
    "Support": [1108, 1197, 309, 10486]
})

fig = px.bar(
    report,
    x="Class",
    y=["Precision", "Recall", "F1-score"],
    barmode="group",
    title="Classification Metrics by Startup Status"
)

fig.update_layout(yaxis_range=[0, 1])

st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    report,
    hide_index=True,
    use_container_width=True
)

# ===========================
# Feature Importance
# ===========================

st.subheader("Feature Importance")

importance = pd.DataFrame({
    "Feature": [
        "last_funding_year",
        "funding_total_usd",
        "first_funding_year",
        "number_of_categories",
        "category_list",
        "founded_year",
        "age_at_last_funding",
        "primary_category",
        "country_code",
        "average_funding_per_round"
    ],
    "Importance": [
        0.0607,
        0.0471,
        0.0382,
        0.0236,
        0.0158,
        0.0156,
        0.0136,
        0.0133,
        0.0112,
        0.0085
    ]
})

importance = importance.sort_values("Importance")

fig = px.bar(
    importance,
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    color_continuous_scale="Blues",
    title="Permutation Feature Importance"
)

st.plotly_chart(fig, use_container_width=True)

# ===========================
# Class Imbalance
# ===========================

st.subheader("Class Imbalance")

distribution = report[["Class", "Support"]]

fig = px.pie(
    distribution,
    names="Class",
    values="Support",
    hole=0.45,
    title="Test Dataset Class Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# ===========================
# Temporal Bias
# ===========================

st.subheader("Temporal Bias Analysis")

temporal = pd.DataFrame({
    "Experiment": [
        "With Calendar Years",
        "Without Calendar Years"
    ],
    "Macro F1": [0.499, 0.441]
})

fig = px.bar(
    temporal,
    x="Experiment",
    y="Macro F1",
    color="Experiment",
    text_auto=True
)

st.plotly_chart(fig, use_container_width=True)

st.warning(
    "The dataset is historical. Calendar-year features "
    "may introduce temporal bias. Model scores are not "
    "calibrated probabilities of future startup outcomes."
)
