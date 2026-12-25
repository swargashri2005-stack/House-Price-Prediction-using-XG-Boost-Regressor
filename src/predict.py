"""Predict a house price with the saved pipeline.

Run from the project root:  python -m src.predict
"""
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import RAW_FEATURES

MODEL_PATH = (Path(__file__).resolve().parents[1]
              / "models" / "house_price_xgboost_model.pkl")

SAMPLE_HOUSE = {
    "date": "2015-05-01", "bedrooms": 3, "bathrooms": 2.25,
    "sqft_living": 2000, "sqft_lot": 7500, "floors": 2.0, "waterfront": 0,
    "view": 0, "condition": 3, "grade": 8, "sqft_above": 1600,
    "sqft_basement": 400, "yr_built": 1990, "yr_renovated": 0,
    "zipcode": 98052, "lat": 47.68, "long": -122.12,
    "sqft_living15": 1950, "sqft_lot15": 7500,
}


def load_model(path=MODEL_PATH):
    """Load the saved pipeline. Only load model files you trust."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run the notebook first.")
    return joblib.load(path)


def predict_price(house, model=None):
    """Return the estimated price (USD) for one house given as a dict."""
    missing = sorted(set(RAW_FEATURES) - set(house))
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    if house["sqft_living"] <= 0 or house["sqft_lot"] <= 0:
        raise ValueError("Areas must be positive.")
    model = model if model is not None else load_model()
    known = model.named_steps["encode"].named_transformers_["zipcode"].categories_[0]
    if int(house["zipcode"]) not in known:
        print(f"Warning: zipcode {house['zipcode']} was not seen in training; "
              "the estimate is less reliable.")
    return float(model.predict(pd.DataFrame([house]))[0])


if __name__ == "__main__":
    print(f"Estimated house value: ${predict_price(SAMPLE_HOUSE):,.0f}")
