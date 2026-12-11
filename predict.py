"""Load the saved model and predict the status of one or many startups.

Example
-------
    from src.predict import load_model, predict_startup

    bundle = load_model()
    predict_startup(bundle, category_list="Software|Mobile", funding_total_usd=2_500_000,
                    funding_rounds=2, country_code="USA", state_code="CA", region="SF Bay Area",
                    city="San Francisco", founded_at="2012-03-01",
                    first_funding_at="2013-01-15", last_funding_at="2014-06-30")
    # -> {'acquired': 0.12, 'closed': 0.08, 'ipo': 0.01, 'operating': 0.79}
"""
from pathlib import Path

import joblib
import pandas as pd

from .features import RAW_COLUMNS, engineer_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "startup_status_multiclass_lgbm.joblib"


def load_model(path=DEFAULT_MODEL_PATH):
    """Returns a dict with keys: model, label_encoder, class_names, feature_columns."""
    return joblib.load(path)


def predict_proba_df(bundle, raw: pd.DataFrame) -> pd.DataFrame:
    """raw: DataFrame with RAW_COLUMNS. Returns one probability column per class."""
    feats = engineer_features(raw[RAW_COLUMNS])[bundle["feature_columns"]]
    proba = bundle["model"].predict_proba(feats)
    return pd.DataFrame(proba, columns=bundle["class_names"], index=raw.index)


def predict_startup(bundle, *, category_list=None, funding_total_usd=None, funding_rounds=1,
                    country_code=None, state_code=None, region=None, city=None,
                    founded_at=None, first_funding_at=None, last_funding_at=None) -> dict:
    """Predict one startup. Unknown values can be left as None. Returns {class_name: probability}."""
    row = pd.DataFrame([{
        "category_list": category_list, "funding_total_usd": funding_total_usd,
        "country_code": country_code, "state_code": state_code, "region": region, "city": city,
        "funding_rounds": funding_rounds, "founded_at": founded_at,
        "first_funding_at": first_funding_at, "last_funding_at": last_funding_at,
    }])
    return {k: float(v) for k, v in predict_proba_df(bundle, row).iloc[0].items()}
