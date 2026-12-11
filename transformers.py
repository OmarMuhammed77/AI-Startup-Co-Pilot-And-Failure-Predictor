"""Custom scikit-learn transformers used by the multiclass startup-status model.

They live in this module (not inside the notebook) so the saved model can be
loaded from anywhere: ``from src.transformers import FrequencyEncoder`` is what
the pickle file refers to.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its relative frequency in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.maps_ = {c: X[c].fillna("unknown").value_counts(normalize=True).to_dict() for c in self.cols_}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([X[c].fillna("unknown").map(self.maps_[c]).fillna(0.0).astype(float).values
                                for c in self.cols_])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{c}_freq" for c in self.cols_])


class TopCategoryFlags(BaseEstimator, TransformerMixin):
    """0/1 flag for each of the top-N market categories found in the pipe-separated category_list."""

    def __init__(self, top_n=40):
        self.top_n = top_n

    def fit(self, X, y=None):
        s = pd.Series(np.asarray(X).ravel()).fillna("unknown")
        counts = s.str.split("|").explode().str.strip().value_counts().drop("unknown", errors="ignore")
        self.top_ = counts.head(self.top_n).index.tolist()
        return self

    def transform(self, X):
        s = pd.Series(np.asarray(X).ravel()).fillna("unknown").str.split("|").apply(set)
        return np.column_stack([s.apply(lambda cs, c=c: int(c in cs)).values for c in self.top_])

    def get_feature_names_out(self, input_features=None):
        return np.array([f"cat_{c.replace(' ', '_')}" for c in self.top_])
