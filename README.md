# FRED Future Volatility Forecasting (OLS & Ridge Regression)

A time-series machine learning pipeline that models and predicts future S&P 500 realized volatility using Federal Reserve Economic Data (FRED) series (`SP500`, `VIXCLS`, and macroeconomic/market indicators), comparing Ordinary Least Squares (OLS) against L2-regularized **Ridge regression**.

## Overview

Financial volatility tends to cluster over time and reacts to shifts in market stress, implied volatility, and macroeconomic conditions. This project builds a clean, leak-free modeling workflow to:

- Engineer stationary volatility and implied-vs.-realized spread features (`vol_5d`, `vol_21d`, `vix`, `vix_spread`) alongside FRED series.
- Construct a forward-looking volatility target (`target_future_vol`) while strictly preventing look-ahead leakage in predictor features (`X`).
- Compare baseline **Linear Regression (OLS)** with a **`StandardScaler` + `Ridge`** pipeline across regularization strengths (`alpha`).
- Evaluate out-of-sample performance using forward chronological splits (`TimeSeriesSplit`).

## Key Modeling & Engineering Choices

- **Feature Scaling Inside Pipelines:** `StandardScaler` is placed inside `make_pipeline(StandardScaler(), Ridge(alpha=...))` so mean and standard deviation are computed strictly on each training fold—never on validation or test data.
- **L2 Regularization (`Ridge`):** Penalizes large squared weights ($\alpha \sum \beta_j^2$) to stabilize correlated volatility and macro features and reduce out-of-sample variance compared to unregularized OLS.
- **Time-Series Integrity:** Avoids negative feature shifts on `X` that would leak future observations into earlier rows, and uses `TimeSeriesSplit` to respect chronological order.
- **Evaluation Metrics:** Tracks MSE/RMSE, $R^2$, and Adjusted $R^2$ (carefully distinguishing explained sum of squares vs. residual error), benchmarked against simple persistence baselines.

## Repository Structure

```text
├── notebooks/        # Exploratory data analysis, correlation heatmaps, and modeling experiments
├── src/              # Data loading, feature engineering, pipeline training, and evaluation scripts
├── data/             # Raw/processed FRED extracts (if applicable)
└── README.md