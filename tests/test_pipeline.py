"""Automated test suite for AI Startup Co-Pilot & Failure Predictor.

Run with:
    pytest -v
or:
    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

from src.copilot import classify_failure_risk

try:
    import numpy as np
    import pandas as pd
    from src.copilot import generate_rule_based_advice
    from src.explain import explain_startup, format_feature_name
    from src.features import RAW_COLUMNS, engineer_features
    from src.predict import load_model, predict_startup
    from src.transformers import FrequencyEncoder, TopCategoryFlags

    HAS_ML_DEPS = True
except ImportError:
    HAS_ML_DEPS = False


class TestRiskClassification(unittest.TestCase):
    def test_risk_tiers(self):
        self.assertEqual(classify_failure_risk(0.45)[0], "High Risk")
        self.assertEqual(classify_failure_risk(0.25)[0], "Moderate Risk")
        self.assertEqual(classify_failure_risk(0.10)[0], "Low Risk")


@unittest.skipUnless(HAS_ML_DEPS, "ML dependencies (pandas, scikit-learn, lightgbm, joblib) not installed")
class TestFeatureEngineeringAndModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model()

    def test_engineer_features_handles_empty_and_missing(self):
        raw = pd.DataFrame([
            {
                "category_list": "",
                "funding_total_usd": None,
                "country_code": "",
                "state_code": "",
                "region": None,
                "city": "   ",
                "funding_rounds": 0,
                "founded_at": None,
                "first_funding_at": "invalid-date",
                "last_funding_at": None,
            }
        ])
        feats = engineer_features(raw[RAW_COLUMNS])
        self.assertEqual(feats.loc[0, "country_code"], "UNKNOWN")
        self.assertEqual(feats.loc[0, "category_list"], "unknown")
        self.assertEqual(feats.loc[0, "is_funding_missing"], 1)
        self.assertEqual(feats.loc[0, "is_country_missing"], 1)
        self.assertEqual(feats.loc[0, "is_category_missing"], 1)
        self.assertTrue(pd.isna(feats.loc[0, "average_funding_per_round"]))

    def test_engineer_features_valid_chronology(self):
        raw = pd.DataFrame([
            {
                "category_list": "Software|Mobile|SaaS",
                "funding_total_usd": 3_000_000,
                "country_code": "usa",
                "state_code": "CA",
                "region": "SF Bay Area",
                "city": "San Francisco",
                "funding_rounds": 3,
                "founded_at": "2012-01-01",
                "first_funding_at": "2013-01-01",
                "last_funding_at": "2014-01-01",
            }
        ])
        feats = engineer_features(raw[RAW_COLUMNS])
        self.assertEqual(feats.loc[0, "country_code"], "USA")
        self.assertEqual(feats.loc[0, "primary_category"], "software")
        self.assertEqual(feats.loc[0, "number_of_categories"], 3)
        self.assertEqual(feats.loc[0, "has_multiple_funding_rounds"], 1)
        self.assertAlmostEqual(feats.loc[0, "average_funding_per_round"], 1_000_000.0)
        self.assertGreater(feats.loc[0, "time_to_first_funding"], 360)

    def test_transformers_fit_transform(self):
        df = pd.DataFrame({"country_code": ["USA", "USA", "GBR", None]})
        enc = FrequencyEncoder().fit(df)
        out = enc.transform(pd.DataFrame({"country_code": ["USA", "EGY"]}))
        self.assertAlmostEqual(out[0, 0], 0.5)
        self.assertAlmostEqual(out[1, 0], 0.0)

        cats = pd.DataFrame({"category_list": ["software|mobile", "software", "biotech"]})
        flags = TopCategoryFlags(top_n=2).fit(cats)
        f_out = flags.transform(pd.DataFrame({"category_list": ["software|ai"]}))
        self.assertEqual(f_out.shape, (1, 2))
        self.assertEqual(int(f_out[0, 0]), 1)

    def test_predict_and_explain_startup(self):
        sample = dict(
            category_list="Software|Mobile",
            funding_total_usd=2_500_000,
            funding_rounds=2,
            country_code="USA",
            state_code="CA",
            region="SF Bay Area",
            city="San Francisco",
            founded_at="2012-03-01",
            first_funding_at="2013-01-15",
            last_funding_at="2014-06-30",
        )
        probs = predict_startup(self.bundle, **sample)
        self.assertEqual(set(probs.keys()), {"acquired", "closed", "ipo", "operating"})
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)
        for v in probs.values():
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)

        exp = explain_startup(self.bundle, **sample)
        self.assertIn("closed", exp["shap_by_class"])
        self.assertFalse(exp["shap_by_class"]["closed"].empty)
        self.assertTrue(format_feature_name("flags__cat_software").startswith("Category:"))

        advice = generate_rule_based_advice(sample, exp)
        self.assertIn("risk_tier", advice)
        self.assertTrue(len(advice["recommendations"]) >= 1)


if __name__ == "__main__":
    unittest.main()
