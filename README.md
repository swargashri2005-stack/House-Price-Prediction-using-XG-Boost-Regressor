<div align="center">

# 🏠 House Price Prediction Using XGBoost Regressor

**An end-to-end, leakage-safe regression project on King County (USA) house sales**

![Python](https://img.shields.io/badge/Python-3.10%2B-0B2545)
![XGBoost](https://img.shields.io/badge/XGBoost-Regressor-1F6FB2)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-1F6FB2)
![Jupyter](https://img.shields.io/badge/Jupyter-%2F%20Colab-0B2545)
![License](https://img.shields.io/badge/License-MIT-8DB9E0)

</div>

The tuned model reaches **R² 0.912** and a **mean absolute error of $61,065** on unseen test homes.

## Problem Statement
Manual property valuation is slow and prone to bias, and wrong pricing delays sales or loses money. This project estimates the sale price (`price`, continuous) from size, quality, age, location and neighbourhood.

## Objectives
- Explore the data and engineer meaningful features.
- Build a baseline XGBoost model and tune it.
- Evaluate honestly on untouched data.
- Save a pipeline that predicts from raw house details.

## Key Features
- One pipeline for feature engineering, encoding and prediction
- Repeat sales of the same house kept on one side of every split
- 5-fold cross-validation and randomized hyperparameter search
- Gain and SHAP feature analysis
- Command-line prediction script

## Machine Learning Concepts
Supervised regression, decision trees, ensemble learning, bagging vs boosting, gradient boosting, regularisation, one-hot encoding, cross-validation, hyperparameter search and SHAP.

## XGBoost Regressor
XGBoost builds shallow trees **one after another**. Each new tree uses the gradient (and second derivative) of the loss to correct the errors of the trees before it, and its contribution is shrunk by the learning rate. Penalties on tree size and leaf weights limit overfitting. It suits this task because price depends on non-linear interactions, and it needs no feature scaling.

## Dataset
`kc_house_data.csv`: 21,613 sales, 21 columns, 2 May 2014 to 27 May 2015. Prices are in **US dollars**. It has no missing values or exact duplicate rows, but 177 rows are repeat sales of an earlier `id`.

The CSV is not committed. Download it from a source you are permitted to use (it is widely shared as "House Sales in King County, USA"), check its terms, and place it at `dataset/kc_house_data.csv`.

## Feature Descriptions
| Column | Description |
|---|---|
| `id` | Property identifier (used only to group repeat sales) |
| `date` | Sale date |
| `price` | **Target**: sale price |
| `bedrooms`, `bathrooms`, `floors` | Core dimensions |
| `sqft_living`, `sqft_lot` | Interior and land area |
| `sqft_above`, `sqft_basement` | Area above and below ground |
| `waterfront` | 1 if on the water |
| `view`, `condition`, `grade` | Ratings: view 0-4, condition 1-5, construction grade 1-13 |
| `yr_built`, `yr_renovated` | Construction and renovation year (0 = never) |
| `zipcode`, `lat`, `long` | Location |
| `sqft_living15`, `sqft_lot15` | Living and lot area of 15 nearest neighbours |

## Technology Stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost, joblib, Jupyter / Google Colab.

## Architecture
```mermaid
flowchart LR
    A[Raw house data] --> B[HouseFeatureEngineer]
    B --> C[One-hot zipcode]
    C --> D["XGBoost on log(price)"]
    D --> E[Price in USD]
```

## Implementation Workflow
```mermaid
flowchart TD
    A[Inspect data] --> B[EDA]
    B --> C[Group train/test split]
    C --> D[Baseline model]
    D --> E[5-fold CV and target choice]
    E --> F[Randomized search]
    F --> G[Select by CV, confirm on test]
    G --> H[Save pipeline and predict]
```

## Exploratory Data Analysis
Price is strongly right-skewed (skewness 4.02; median $450,000, mean $540,088). `sqft_living` (r = 0.70) and `grade` (r = 0.67) correlate most with price.

![Price distribution](images/price_distribution.png)
![Correlation heatmap](images/correlation_heatmap.png)
![Geographic prices](images/geographic_prices.png)

## Data Preprocessing and Feature Engineering
| Feature | Definition |
|---|---|
| `sale_year`, `sale_month` | From `date` |
| `house_age` | Sale year minus year built (minimum 0) |
| `is_renovated` | Renovated on or before the sale year |
| `renovation_age` | Years since renovation, -1 if never |
| `living_lot_ratio` | Living area / lot area |
| `living_vs_neighbors` | Living area / neighbours' living area |

Expensive homes are kept. The one record with more than 15 bedrooms (33) is treated as missing. `zipcode` is one-hot encoded and nothing is scaled.

## Model Training
- **Split:** 80/20 by property `id` (`GroupShuffleSplit`, `random_state=42`): 17,289 training and 4,324 test rows.
- **Baseline:** `n_estimators=100`, `learning_rate=0.1`, `max_depth=5`, raw price target.

## Cross-Validation
Five-fold `GroupKFold` on training data only, with the whole pipeline refitted per fold.

| Baseline parameters | MAE | RMSE | MAPE | R² |
|---|---|---|---|---|
| Raw price target | $68,553 | $127,905 ± 7,806 | 13.07% | 0.877 |
| log(price) target | $66,804 | $126,919 ± 10,124 | 12.34% | 0.879 |

The log target was chosen. Its RMSE gain is within fold-to-fold variation; MAPE improves more clearly.

## Hyperparameter Optimization
`RandomizedSearchCV`, 20 candidates x 5 folds, scored by RMSE. Best values:

| Parameter | Value | Parameter | Value |
|---|---|---|---|
| `n_estimators` | 700 | `colsample_bytree` | 0.6 |
| `max_depth` | 6 | `gamma` | 0.001 |
| `learning_rate` | 0.05 | `reg_alpha` | 0.1 |
| `subsample` | 0.9 | `reg_lambda` | 3 |
| `min_child_weight` | 10 | Best CV RMSE | $117,402 |

## Model Evaluation
| Metric (test set) | Baseline | Tuned (final) |
|---|---|---|
| MAE | $67,909 | **$61,065** |
| MSE (USD²) | 1.362e10 | **1.230e10** |
| RMSE | $116,717 | **$110,895** |
| MAPE | 12.93% | **11.31%** |
| R² | 0.9025 | **0.9120** |

The final model was selected on cross-validation (RMSE $127,905 to $117,402); the test set confirms it. Training R² is 0.97, so some overfitting remains.

![Actual vs predicted](images/actual_vs_predicted.png)
![Residuals](images/residual_plot.png)

## Feature Importance
Share of total gain: `lat` 27.5%, `grade` 26.3%, `sqft_living` 18.5%, `sqft_living15` 5.4%, `long` 3.8%. SHAP ranks `lat`, `sqft_living` and `grade` highest. Importance shows predictive contribution, **not causation**.

![Feature importance](images/feature_importance.png)
![SHAP importance](images/shap_importance.png)

## Sample Prediction
```python
from src.predict import predict_price, SAMPLE_HOUSE
print(predict_price(SAMPLE_HOUSE))
```
The sample (3 bed, 2.25 bath, 2,000 sq ft, grade 8, zipcode 98052, sale date 2015-05-01) is estimated at **$583,469**. It is an illustrative input, not a real listing.

## Project Structure
```
House-Price-Prediction-XGBoost/
├── House_Price_Prediction_XGBoost.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── kc_house_data.csv     # put kc_house_data.csv here
├── models/           # saved pipeline
├── images/           # charts
└── src/
    ├── __init__.py
    ├── preprocessing.py
    └── predict.py
```

## Requirements
Python 3.10+ and the packages in `requirements.txt`.

## Installation
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd House-Price-Prediction-XGBoost
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run
```bash
jupyter notebook House_Price_Prediction_XGBoost.ipynb   # Run > Run All Cells
python -m src.predict                                   # sample prediction
```
Training takes a few minutes, mostly in the search.

**Google Colab:** upload the notebook, run all cells, and upload the project ZIP and the CSV when asked.

Reported figures come from Python 3.12, scikit-learn 1.9.1 and XGBoost 3.5.0. With scikit-learn 1.6.1 and XGBoost 2.1.4 the notebook also runs, with slightly different results (test R² 0.914, MAE $61,138).

The saved `.pkl` depends on library versions. If it fails to load, run the notebook to recreate it. Only load model files you trust.

## Results and Conclusion
Tuned XGBoost predicts these sales with a typical percentage error of about 11% and explains about 91% of test price variation. It reflects one county in 2014-2015 and must not be used to value property today. Dollar errors are largest for the most expensive homes.

## Future Improvements
- Time-based validation
- Prediction intervals with quantile regression
- School, transit and amenity data
- LightGBM and CatBoost comparison
- A Streamlit web app


## Author
**Swargashri Shit**

B.Tech in Information Technology  
Government College of Engineering and Ceramic Technology (GCECT), Kolkata

GitHub: [My Profile](https://github.com/swargashri2005-stack)
