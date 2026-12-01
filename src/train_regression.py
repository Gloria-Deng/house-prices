"""Stacked tabular regression pipeline for House Prices (RMSLE)."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["TotalSF"] = out["TotalBsmtSF"].fillna(0) + out["1stFlrSF"].fillna(0) + out["2ndFlrSF"].fillna(0)
    out["TotalBath"] = (
        out["FullBath"].fillna(0)
        + 0.5 * out["HalfBath"].fillna(0)
        + out["BsmtFullBath"].fillna(0)
        + 0.5 * out["BsmtHalfBath"].fillna(0)
    )
    out["TotalPorchSF"] = (
        out["OpenPorchSF"].fillna(0)
        + out["EnclosedPorch"].fillna(0)
        + out["3SsnPorch"].fillna(0)
        + out["ScreenPorch"].fillna(0)
    )
    out["HouseAge"] = (out["YrSold"] - out["YearBuilt"]).clip(lower=0)
    out["RemodAge"] = (out["YrSold"] - out["YearRemodAdd"]).clip(lower=0)
    out["HasPool"] = (out["PoolArea"].fillna(0) > 0).astype(int)
    out["Has2ndFlr"] = (out["2ndFlrSF"].fillna(0) > 0).astype(int)
    out["Qual_x_TotalSF"] = out["OverallQual"].fillna(0) * np.log1p(out["TotalSF"].clip(lower=0))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv")
    test = pd.read_csv(args.data_dir / "test.csv")
    y = np.log1p(train["SalePrice"].to_numpy(dtype=np.float64))

    tr_fe = engineer(train.drop(columns=["Id", "SalePrice"]))
    te_fe = engineer(test.drop(columns=["Id"]))
    num_cols = [c for c in tr_fe.columns if pd.api.types.is_numeric_dtype(tr_fe[c])]
    cat_cols = [c for c in tr_fe.columns if c not in num_cols]

    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()), num_cols),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"), OneHotEncoder(handle_unknown="ignore")), cat_cols),
    ])

    X_tr_lin = pre.fit_transform(tr_fe)
    X_te_lin = pre.transform(te_fe)

    tr_tree, te_tree = tr_fe.copy(), te_fe.copy()
    for c in cat_cols:
        cats = pd.Index(tr_tree[c].fillna("Missing").astype(str).unique())
        tr_tree[c] = pd.Categorical(tr_tree[c].fillna("Missing").astype(str), categories=cats)
        te_tree[c] = pd.Categorical(te_tree[c].fillna("Missing").astype(str), categories=cats)

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof_lin = np.zeros(len(train))
    oof_lgb = np.zeros(len(train))
    pred_lin = np.zeros(len(test))
    pred_lgb = np.zeros(len(test))

    for tr_i, va_i in kf.split(tr_fe):
        ridge = Ridge(alpha=12.0)
        ridge.fit(X_tr_lin[tr_i], y[tr_i])
        oof_lin[va_i] = ridge.predict(X_tr_lin[va_i])
        pred_lin += ridge.predict(X_te_lin) / args.folds

        lgb = LGBMRegressor(n_estimators=1200, learning_rate=0.02, num_leaves=12, subsample=0.8, colsample_bytree=0.7, random_state=42, verbose=-1)
        lgb.fit(tr_tree.iloc[tr_i], y[tr_i])
        oof_lgb[va_i] = lgb.predict(tr_tree.iloc[va_i])
        pred_lgb += lgb.predict(te_tree) / args.folds

    oof_blend = 0.45 * oof_lin + 0.55 * oof_lgb
    print(f"10-Fold RMSLE | Ridge={root_mean_squared_error(y, oof_lin):.5f} LGBM={root_mean_squared_error(y, oof_lgb):.5f} Blend={root_mean_squared_error(y, oof_blend):.5f}")

    final_price = np.expm1(0.45 * pred_lin + 0.55 * pred_lgb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": test["Id"], "SalePrice": final_price}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
