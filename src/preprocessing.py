"""Feature engineering and pipeline construction.

The code lives in a module (not only in the notebook) so that the saved
model can be loaded from any script.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

TARGET = "price"
ID_COLUMN = "id"
RAW_FEATURES = [
    "date", "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
    "waterfront", "view", "condition", "grade", "sqft_above",
    "sqft_basement", "yr_built", "yr_renovated", "zipcode", "lat", "long",
    "sqft_living15", "sqft_lot15",
]
# A home with more bedrooms than this is treated as a data-entry error.
MAX_PLAUSIBLE_BEDROOMS = 15


class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn raw house records into model features.

    Every rule uses only the row itself and never the price, so nothing is
    learned from the data and nothing can leak from the test set.
    """

    def fit(self, X, y=None):
        self.feature_names_out_ = list(self._engineer(X).columns)
        return self

    def transform(self, X):
        return self._engineer(X)[self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    def _engineer(self, X):
        missing = sorted(set(RAW_FEATURES) - set(X.columns))
        if missing:
            raise ValueError(f"Missing input columns: {missing}")

        df = X[RAW_FEATURES].copy()
        sale_date = pd.to_datetime(df.pop("date").astype(str), format="ISO8601")
        df["sale_year"] = sale_date.dt.year
        df["sale_month"] = sale_date.dt.month

        # Implausible values become missing; XGBoost handles NaN natively.
        df["bedrooms"] = df["bedrooms"].where(
            df["bedrooms"] <= MAX_PLAUSIBLE_BEDROOMS, np.nan)

        # Some homes were sold before construction finished (age -1 -> 0).
        df["house_age"] = (df["sale_year"] - df.pop("yr_built")).clip(lower=0)

        # 0 means "never renovated". A renovation dated after the sale had not
        # happened yet when the price was agreed, so it is ignored.
        renovated_in = df.pop("yr_renovated")
        renovated = (renovated_in > 0) & (renovated_in <= df["sale_year"])
        df["is_renovated"] = renovated.astype(int)
        df["renovation_age"] = np.where(
            renovated, df["sale_year"] - renovated_in, -1)

        df["living_lot_ratio"] = df["sqft_living"] / df["sqft_lot"]
        df["living_vs_neighbors"] = df["sqft_living"] / df["sqft_living15"]
        df["zipcode"] = df["zipcode"].astype(int)
        return df


def build_pipeline(log_target=False, **xgb_params):
    """Feature engineering -> one-hot zipcode -> XGBoost.

    With ``log_target=True`` the model learns log(price) and predictions are
    converted back to dollars automatically.
    """
    encoder = ColumnTransformer(
        [("zipcode", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          ["zipcode"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    params = {"objective": "reg:squarederror", "random_state": 42,
              "tree_method": "hist", "n_jobs": -1}
    params.update(xgb_params)
    model = XGBRegressor(**params)
    if log_target:
        model = TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([("features", HouseFeatureEngineer()),
                     ("encode", encoder),
                     ("model", model)])


def get_booster_model(pipeline):
    """Return the fitted XGBRegressor inside a pipeline."""
    model = pipeline.named_steps["model"]
    return getattr(model, "regressor_", model)
