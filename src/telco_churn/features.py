"""Feature transformations, fitted inside the model pipeline."""

from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from telco_churn.data import CATEGORIES, NUMERIC


def build_preprocessor(n_knots: int = 5) -> ColumnTransformer:
    splines = make_pipeline(SplineTransformer(n_knots=n_knots, knots="quantile"), StandardScaler())
    one_hot = OneHotEncoder(drop="if_binary", handle_unknown="ignore")
    return make_column_transformer((splines, NUMERIC), (one_hot, list(CATEGORIES)))
