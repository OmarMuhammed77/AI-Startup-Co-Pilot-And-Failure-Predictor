# Using the trained model (for the Streamlit / deployment part)

The multiclass model predicts a startup's **status**: `acquired`, `closed`, `ipo` or `operating`
(returned as one probability per class). Training and evaluation are in `Notebooks/03_multiclass_modeling.ipynb`.

## Quick start

Run from the **repo root** (the folder that contains `src/` and `models/`):

```python
from src.predict import load_model, predict_startup

bundle = load_model()          # loads models/startup_status_multiclass_lgbm.joblib

predict_startup(
    bundle,
    category_list="Software|Mobile",      # market categories separated by |
    funding_total_usd=2_500_000,
    funding_rounds=2,
    country_code="USA",                   # 3-letter code, e.g. USA, GBR, IND
    state_code="CA", region="SF Bay Area", city="San Francisco",
    founded_at="2012-03-01",              # dates as YYYY-MM-DD
    first_funding_at="2013-01-15",
    last_funding_at="2014-06-30",
)
# -> {'acquired': 0.17, 'closed': 0.06, 'ipo': 0.01, 'operating': 0.76}
```

* Any input can be left as `None` (unknown). The model handles missing values, but predictions get less reliable the less you provide. Funding amount, number of rounds and the three dates matter most.
* For many startups at once use `predict_proba_df(bundle, df)` where `df` has the columns listed in `src/features.py -> RAW_COLUMNS`.
* The class with the highest probability is the predicted status.

## Files

| File | Purpose |
|---|---|
| `models/startup_status_multiclass_lgbm.joblib` | Saved model bundle (pipeline + label encoder + class names + feature columns) |
| `src/transformers.py` | Two custom preprocessing classes the saved model needs to be loaded |
| `src/features.py` | Turns the raw fields above into the 23 model features |
| `src/predict.py` | `load_model`, `predict_startup`, `predict_proba_df` |

Install dependencies with `pip install -r requirements.txt` (Streamlit should be added for the app).
**Keep the library versions from requirements.txt close to those used for training, otherwise loading a pickled model may warn or fail.**

## Things to be honest about in the app / presentation

* Test performance: macro-F1 **0.50** (an "always operating" baseline scores 0.22), macro ROC-AUC 0.85.
* `operating` is predicted well (F1 0.87); `acquired` 0.43, `closed` 0.35, `ipo` 0.35.
* The data is a ~2015 snapshot and part of the signal is its timing (without the year columns macro-F1 drops to 0.44).
  The probabilities are **not calibrated** and should be shown as "risk indicators", not exact chances.
