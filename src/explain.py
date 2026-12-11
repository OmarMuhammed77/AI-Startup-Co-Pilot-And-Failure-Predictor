"""Local TreeSHAP explainability for the saved LightGBM startup-status pipeline.

Uses LightGBM's native TreeSHAP implementation (``pred_contrib=True``), which
produces exact Shapley values in log-odds space without requiring extra heavy
runtime dependencies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import RAW_COLUMNS, engineer_features

FEATURE_LABELS: dict[str, str] = {
    "num__funding_total_usd": "Total Funding (USD)",
    "num__funding_rounds": "Funding Rounds",
    "num__founded_year": "Founded Year",
    "num__founded_month": "Founded Month",
    "num__first_funding_year": "First Funding Year",
    "num__last_funding_year": "Last Funding Year",
    "num__time_to_first_funding": "Days to First Funding",
    "num__age_at_last_funding": "Age at Last Funding (Years)",
    "num__funding_duration": "Funding Duration (Days)",
    "num__average_funding_per_round": "Avg Funding per Round",
    "num__has_multiple_funding_rounds": "Multiple Funding Rounds Flag",
    "num__number_of_categories": "Number of Market Categories",
    "num__has_multiple_categories": "Multiple Categories Flag",
    "num__is_funding_missing": "Missing Funding Flag",
    "num__is_founded_date_missing": "Missing Founded Date Flag",
    "num__is_country_missing": "Missing Country Flag",
    "num__is_category_missing": "Missing Category Flag",
    "freq__country_code_freq": "Country Market Frequency",
    "freq__state_code_freq": "State Frequency",
    "freq__region_freq": "Region Frequency",
    "freq__city_freq": "City Frequency",
    "freq__primary_category_freq": "Primary Category Frequency",
}


def format_feature_name(raw_name: str) -> str:
    """Convert pipeline feature names (e.g. 'flags__cat_software') into readable labels."""
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    if raw_name.startswith("flags__cat_"):
        cat = raw_name.removeprefix("flags__cat_").replace("_", " ").title()
        return f"Category: {cat}"
    if "__" in raw_name:
        return raw_name.split("__", 1)[1].replace("_", " ").title()
    return raw_name.replace("_", " ").title()


def _build_raw_row(
    *,
    category_list=None,
    funding_total_usd=None,
    funding_rounds=1,
    country_code=None,
    state_code=None,
    region=None,
    city=None,
    founded_at=None,
    first_funding_at=None,
    last_funding_at=None,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "category_list": category_list,
        "funding_total_usd": funding_total_usd,
        "country_code": country_code,
        "state_code": state_code,
        "region": region,
        "city": city,
        "funding_rounds": funding_rounds,
        "founded_at": founded_at,
        "first_funding_at": first_funding_at,
        "last_funding_at": last_funding_at,
    }])


def explain_startup(
    bundle: dict,
    *,
    category_list=None,
    funding_total_usd=None,
    funding_rounds=1,
    country_code=None,
    state_code=None,
    region=None,
    city=None,
    founded_at=None,
    first_funding_at=None,
    last_funding_at=None,
) -> dict:
    """Compute probabilities and exact TreeSHAP contributions per class for one startup.

    Returns a dict with:
      - ``probabilities``: {class_name: float}
      - ``shap_by_class``: {class_name: DataFrame[feature, label, value, shap_value, abs_shap]}
      - ``expected_values``: {class_name: float}
    """
    row = _build_raw_row(
        category_list=category_list,
        funding_total_usd=funding_total_usd,
        funding_rounds=funding_rounds,
        country_code=country_code,
        state_code=state_code,
        region=region,
        city=city,
        founded_at=founded_at,
        first_funding_at=first_funding_at,
        last_funding_at=last_funding_at,
    )
    feats = engineer_features(row[RAW_COLUMNS])[bundle["feature_columns"]]
    pipe = bundle["model"]
    pre = pipe.named_steps["pre"]
    clf = pipe.named_steps["clf"]

    X_t = pre.transform(feats)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    X_t = np.asarray(X_t, dtype=float)

    proba = clf.predict_proba(X_t)[0]
    class_names = list(bundle["class_names"])
    n_classes = len(class_names)

    try:
        feature_names = [str(f) for f in pre.get_feature_names_out()]
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_t.shape[1])]
    n_features = len(feature_names)

    raw_contrib = clf.booster_.predict(X_t, pred_contrib=True)
    arr = np.asarray(raw_contrib, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == n_classes * (n_features + 1):
        arr = arr.reshape(arr.shape[0], n_classes, n_features + 1)
    elif arr.ndim == 3 and arr.shape[0] == n_classes and arr.shape[1] == X_t.shape[0]:
        arr = np.transpose(arr, (1, 0, 2))

    shap_by_class: dict[str, pd.DataFrame] = {}
    expected_values: dict[str, float] = {}

    for idx, cls in enumerate(class_names):
        cls_contrib = arr[0, idx]
        shap_vals = cls_contrib[:-1]
        expected_values[cls] = float(cls_contrib[-1])

        df_cls = pd.DataFrame({
            "feature": feature_names,
            "label": [format_feature_name(f) for f in feature_names],
            "value": X_t[0],
            "shap_value": shap_vals,
            "abs_shap": np.abs(shap_vals),
        }).sort_values("abs_shap", ascending=False).reset_index(drop=True)
        shap_by_class[cls] = df_cls

    return {
        "probabilities": {cls: float(p) for cls, p in zip(class_names, proba)},
        "shap_by_class": shap_by_class,
        "expected_values": expected_values,
        "engineered_features": feats.iloc[0].to_dict(),
    }
