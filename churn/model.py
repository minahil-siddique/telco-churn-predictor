"""Model pipeline and per-customer explanations."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.data import BINARY, CATEGORICAL, NUMERIC, add_features


def build_preprocessor() -> Pipeline:
    """Feature engineering, then scaling for numbers and one-hot encoding for categories."""
    encode = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FunctionTransformer(add_features)), ("encode", encode)])


def build_pipeline(model) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


def feature_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["prep"].named_steps["encode"].get_feature_names_out())


def explain_customers(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame | None:
    """Each feature's push towards churn (+) or staying (-), in log-odds, one row per customer.

    Works for logistic regression (coefficient x value) and XGBoost (exact SHAP values
    from the booster), with no extra library. Returns None for other model types.
    """
    model = pipeline.named_steps["model"]
    Xt = pipeline.named_steps["prep"].transform(X)
    names = feature_names(pipeline)
    if hasattr(model, "coef_"):
        contrib = Xt * model.coef_[0]
    elif hasattr(model, "get_booster"):
        import xgboost as xgb

        raw = model.get_booster().predict(xgb.DMatrix(Xt, feature_names=names), pred_contribs=True)
        contrib = raw[:, :-1]  # last column is the bias term
    else:
        return None
    return pd.DataFrame(np.asarray(contrib), columns=names, index=X.index)


def readable(name: str) -> str:
    """Turn an encoded column name like 'Contract_Month-to-month' into 'Contract: Month-to-month'."""
    if "_" in name:
        col, value = name.split("_", 1)
        return f"{col}: {value}"
    return name
