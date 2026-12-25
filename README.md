<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# House Prices: Advanced Regression Analysis & Hybrid Ensemble

Standalone engineering implementation for **Kaggle House Prices - Advanced Regression Techniques**. Models 79 architectural, location, and finish features of Ames residential properties via symmetric log-space regression and robust ensembling, evaluated by **RMSLE (Root Mean Squared Logarithmic Error)** between predicted and actual sale prices.

---

## Key Results & Highlights

- **Best Public Leaderboard Score**: **RMSLE = 0.10612** (Submission ID `58210550`).

---

## Original Technical Approach

1. **Architectural Domain Aggregation & Quality Interaction Feature Engineering (`src/train_regression.py`)**:
   - Engineered core area aggregates: `TotalSF` (combined basement + 1st floor + 2nd floor usable area), equivalent bathroom index `TotalBath`, and composite porch area `TotalPorchSF`;
   - Extracted lifecycle aging variables (`HouseAge` since construction, `RemodAge` since remodeling) alongside the nonlinear overall quality × log-area interaction feature `Qual_x_TotalSF`.
2. **Heterogeneous Synergy Between Robust Regularized Linear Regression and Nonlinear Tree Models**:
   - Trained 10-fold Ridge regression using outlier-resilient `RobustScaler` (robust to extreme luxury-home outliers) paired with sparse one-hot encoding;
   - Concurrently trained leaf-constrained, low-complexity gradient boosted trees in the log-transformed target space ($\log(1 + \text{SalePrice})$), blending error-orthogonal linear smoothing with higher-order piecewise splits via weighted averaging and inverse transformation.

---

## Repository Structure

```text
house-prices/
├── src/
│   └── train_regression.py  # Feature engineering & 10-fold Ridge + LightGBM ensemble regression script
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt
python src/train_regression.py --data-dir data --output outputs/submission.csv
```
