"""
Builds the XGBoost and neural network figures used in the final report.

Run from the project root:
    python src/make_regression_report_figures.py

Refits the tuned models with the settings chosen in
notebooks/06_regression_xgboost.ipynb and notebooks/07_regression_neural_network.ipynb
and draws page-sized versions of the diagnostic plots.
"""

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
SEED = 42

# same colors as the regression notebooks
COLORS = {"Null Model": "tab:gray", "XGBoost": "tab:green", "Neural Network": "tab:purple"}

df = pd.read_csv(ROOT / "data" / "processed" / "model_df.csv").dropna(subset=["ppa"])
info = json.load(open(ROOT / "data" / "processed" / "regression_feature_lists_after_eda.json"))["regression"]
features, numeric, categorical, binary = info["features"], info["numeric"], info["categorical"], info["binary"]
train, test = df[df.split == "train"], df[df.split == "test"]
Xtr, ytr = train[features], train["ppa"]
Xte, yte = test[features], test["ppa"]

xgb = XGBRegressor(objective="reg:pseudohubererror", base_score=float(ytr.median()), random_state=SEED, n_jobs=1,
                   n_estimators=200, learning_rate=0.02, max_depth=4, min_child_weight=20,
                   subsample=0.7, colsample_bytree=0.5, reg_lambda=50, reg_alpha=2)

binary_missing = ["prev_call_1", "prev_call_2", "prev_call_3"]
preprocessor = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scaler", StandardScaler())]), numeric),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("binary_missing", SimpleImputer(strategy="most_frequent", add_indicator=True), binary_missing),
    ("binary", "passthrough", [c for c in binary if c not in binary_missing]),
])
nn = TransformedTargetRegressor(
    regressor=Pipeline([("preprocessor", preprocessor),
                        ("regressor", MLPRegressor(hidden_layer_sizes=(16,), activation="relu", alpha=10.0,
                                                   max_iter=200, solver="adam", learning_rate_init=0.001,
                                                   early_stopping=False, n_iter_no_change=1000,
                                                   random_state=SEED))]),
    transformer=StandardScaler())

models = {"XGBoost": xgb, "Neural Network": nn}
pred = {}
for name, model in models.items():
    pred[name] = model.fit(Xtr, ytr).predict(Xte)
    print(f"{name}: test R2 = {r2_score(yte, pred[name]):.4f}, "
          f"RMSE = {mean_squared_error(yte, pred[name]) ** 0.5:.4f}, "
          f"predictions {pred[name].min():.3f} to {pred[name].max():.3f}")

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ------------------------------------------------ actual and predicted ppa against the test play index
fig, axes = plt.subplots(2, 1, figsize=(6.8, 5.0), sharex=True, sharey=True)
for ax, name in zip(axes, models):
    ax.plot(yte.values, color="black", lw=0.6, label="Actual")
    ax.plot(pred[name], color=COLORS[name], lw=1.3, label=name)
    ax.axhline(ytr.mean(), color=COLORS["Null Model"], ls="--", lw=1.2, label="Null Model")
    ax.set_ylabel("PPA")
    ax.set_title(name)
    ax.set_ylim(-6, 9.5)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
axes[-1].set_xlabel("Test play index")
fig.tight_layout()
fig.savefig(OUT / "report_regression_actual_vs_predicted.png", dpi=300)
plt.close(fig)

# ------------------------------------------------ predicted vs actual, and residuals
fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.8))
for row, name in enumerate(models):
    ax = axes[row, 0]
    ax.scatter(pred[name], yte, s=9, alpha=0.4, color=COLORS[name])
    limits = [yte.min(), yte.max()]
    ax.plot(limits, limits, "k--", lw=1, label="Perfect prediction")
    ax.set_xlabel("Predicted PPA")
    ax.set_ylabel("Actual PPA")
    ax.set_title(f"{name}: predicted vs. actual")
    ax.legend(frameon=False, loc="upper left", fontsize=8)

    ax = axes[row, 1]
    ax.scatter(pred[name], yte - pred[name], s=9, alpha=0.4, color=COLORS[name])
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel("Predicted PPA")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title(f"{name}: residuals")
fig.tight_layout()
fig.savefig(OUT / "report_regression_scatter_residuals.png", dpi=300)
plt.close(fig)
