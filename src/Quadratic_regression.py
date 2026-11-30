# src/Quadratic_regression.py
#
# Runs two separate quadratic regression experiments:
# 1. Original Quadratic Regression:
#    - Uses the existing "split" column from model_df.csv.
#    - Preserves the original preprocessing and LinearRegression model.
# 2. Quadratic Ridge Regression v2:
#    - Uses GroupShuffleSplit(test_size=0.20, random_state=42).
#    - Preserves the v2 preprocessing, GroupKFold tuning, and Ridge model.
#
# Run from the project root:
#     python src/Quadratic_regression.py

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "model_df.csv"
OUTPUT_DIR = ROOT / "outputs" / "quadratic_regression"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "ppa"
GROUP = "gameId"
SPLIT_COLUMN = "split"

NUMERIC_FEATURES = [
    "distance",
    "yardsToGoal",
    "sec_left_game",
    "score_diff",
    "drive_play_num",
    "prev_yards",
    "pass_rate_last5",
    "pass_rate_game_so_far",
    "team_prior_pass_rate",
    "team_prior_pass_rate_down",
]

BINARY_FEATURES = [
    "is_home",
    "red_zone",
    "goal_to_go",
    "short_yardage",
    "two_minute",
    "trailing_late",
    "first_play_of_game",
    "prev_same_drive",
    "prev_call_1",
    "prev_call_2",
    "prev_call_3",
]

CATEGORICAL_FEATURES = [
    "down",
    "period",
]

FEATURES = (
    NUMERIC_FEATURES
    + BINARY_FEATURES
    + CATEGORICAL_FEATURES
)

RIDGE_ALPHAS = [0.01, 0.1, 1, 10, 100, 1000, 10000]


# =========================================================
# 2. LOAD DATA
# =========================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = FEATURES + [TARGET, GROUP, SPLIT_COLUMN]
missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(
        f"Dataset is missing required columns: {missing_columns}"
    )

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
df = df.dropna(subset=[TARGET, GROUP]).copy()

df[SPLIT_COLUMN] = (
    df[SPLIT_COLUMN].astype(str).str.strip().str.lower()
)

print("=" * 68)
print("COLLEGE FOOTBALL PPA: QUADRATIC REGRESSION EXPERIMENTS")
print("=" * 68)
print(f"Dataset: {DATA_PATH}")
print(f"Total observations: {len(df):,}")
print(f"Target: {TARGET}")


# =========================================================
# 3. SHARED EVALUATION HELPERS
# =========================================================

def calculate_metrics(actual, predicted):
    return {
        "R_squared": r2_score(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
    }


def print_metrics(title, train_metrics, test_metrics):
    print("\n" + "=" * 68)
    print(title.upper())
    print("=" * 68)

    print("\nTRAINING PERFORMANCE")
    print("-" * 40)
    for name, value in train_metrics.items():
        print(f"{name:<15}: {value:.4f}")

    print("\nTESTING PERFORMANCE")
    print("-" * 40)
    for name, value in test_metrics.items():
        print(f"{name:<15}: {value:.4f}")


def save_model_outputs(
    model,
    model_name,
    model_dir,
    X_train,
    X_test,
    y_train,
    y_test,
    train_predictions,
    test_predictions,
    train_metrics,
    test_metrics,
    test_metadata,
):
    model_dir.mkdir(parents=True, exist_ok=True)

    # Metrics
    metrics_df = pd.DataFrame([
        {"Dataset": "Training", **train_metrics},
        {"Dataset": "Testing", **test_metrics},
    ])
    metrics_df.to_csv(model_dir / "metrics.csv", index=False)

    # Predictions, including game identifiers where available
    predictions = test_metadata.copy().reset_index(drop=True)
    predictions["actual_ppa"] = np.asarray(y_test)
    predictions["predicted_ppa"] = np.asarray(test_predictions)
    predictions["residual"] = (
        predictions["actual_ppa"] - predictions["predicted_ppa"]
    )
    predictions.to_csv(model_dir / "predictions.csv", index=False)

    # Coefficients
    preprocessor = model.named_steps["preprocessor"]
    regression = model.named_steps["regression"]
    feature_names = preprocessor.get_feature_names_out()

    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": regression.coef_,
    })
    coefficients["absolute_coefficient"] = (
        coefficients["coefficient"].abs()
    )
    coefficients = coefficients.sort_values(
        "absolute_coefficient", ascending=False
    )
    coefficients.to_csv(model_dir / "coefficients.csv", index=False)

    # Actual vs predicted by observation
    plt.figure(figsize=(10, 6))
    plt.scatter(
        range(len(y_test)), np.asarray(y_test),
        label="Actual PPA", alpha=0.65
    )
    plt.scatter(
        range(len(test_predictions)), test_predictions,
        label="Predicted PPA", alpha=0.65
    )
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title(f"{model_name}: Actual vs. Predicted PPA")
    plt.xlabel("Test Observation")
    plt.ylabel("PPA")
    plt.legend()
    plt.tight_layout()
    plt.savefig(model_dir / "actual_vs_predicted.png", dpi=250)
    plt.close()

    # Actual vs predicted scatter
    actual = np.asarray(y_test)
    predicted = np.asarray(test_predictions)
    low = min(actual.min(), predicted.min())
    high = max(actual.max(), predicted.max())

    plt.figure(figsize=(7, 7))
    plt.scatter(actual, predicted, alpha=0.65)
    plt.plot([low, high], [low, high], linestyle="--")
    plt.title(f"{model_name}: Prediction Accuracy")
    plt.xlabel("Actual PPA")
    plt.ylabel("Predicted PPA")
    plt.tight_layout()
    plt.savefig(model_dir / "prediction_scatter.png", dpi=250)
    plt.close()

    # Residuals vs predicted
    residuals = actual - predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(predicted, residuals, alpha=0.65)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title(f"{model_name}: Residuals vs. Predicted")
    plt.xlabel("Predicted PPA")
    plt.ylabel("Residual")
    plt.tight_layout()
    plt.savefig(model_dir / "residuals_vs_predicted.png", dpi=250)
    plt.close()

    # Residual distribution
    plt.figure(figsize=(8, 6))
    plt.hist(residuals, bins=30, edgecolor="black", alpha=0.8)
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.title(f"{model_name}: Residual Distribution")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Number of Plays")
    plt.tight_layout()
    plt.savefig(model_dir / "residual_distribution.png", dpi=250)
    plt.close()

    # Largest coefficients
    top = coefficients.head(20).sort_values("coefficient")
    plt.figure(figsize=(10, max(6, 0.35 * len(top))))
    plt.barh(top["feature"], top["coefficient"])
    plt.axvline(0, linestyle="--", linewidth=1)
    plt.title(f"{model_name}: 20 Largest Coefficients")
    plt.xlabel("Coefficient")
    plt.ylabel("Expanded predictor")
    plt.tight_layout()
    plt.savefig(model_dir / "top_coefficients.png", dpi=250)
    plt.close()

    # Text summary
    with open(model_dir / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"{model_name}\n")
        f.write("=" * 60 + "\n\n")
        for label, metrics in [
            ("TRAINING", train_metrics),
            ("TESTING", test_metrics),
        ]:
            f.write(f"{label} PERFORMANCE\n")
            f.write("-" * 40 + "\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value:.6f}\n")
            f.write("\n")

        f.write("COEFFICIENTS\n")
        f.write("-" * 40 + "\n")
        f.write(coefficients.to_string(index=False))

    return coefficients


# =========================================================
# 4. ORIGINAL QUADRATIC REGRESSION
#    IMPORTANT: USE THE ORIGINAL CSV 'split' COLUMN
# =========================================================

print("\n\nTraining Original Quadratic Regression...")

original_train_df = df[df[SPLIT_COLUMN] == "train"].copy()
original_test_df = df[df[SPLIT_COLUMN] == "test"].copy()

if original_train_df.empty or original_test_df.empty:
    raise ValueError(
        "The original model requires both 'train' and 'test' "
        "values in the dataset's split column."
    )

X_train_original = original_train_df[FEATURES].copy()
X_test_original = original_test_df[FEATURES].copy()
y_train_original = original_train_df[TARGET].astype(float)
y_test_original = original_test_df[TARGET].astype(float)

print("\nORIGINAL MODEL SPLIT (existing split column)")
print("-" * 50)
print(f"Training observations: {len(X_train_original):,}")
print(f"Testing observations: {len(X_test_original):,}")
print(
    "Training games:",
    original_train_df[GROUP].nunique()
)
print(
    "Testing games:",
    original_test_df[GROUP].nunique()
)

# This preprocessing matches the uploaded original script:
# numeric = median imputation -> StandardScaler -> PolynomialFeatures
# No second StandardScaler after polynomial expansion.
original_numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    (
        "quadratic",
        PolynomialFeatures(degree=2, include_bias=False),
    ),
])

original_binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
])

original_categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OneHotEncoder(drop="first", handle_unknown="ignore"),
    ),
])

original_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric_quadratic",
            original_numeric_pipeline,
            NUMERIC_FEATURES,
        ),
        ("binary", original_binary_pipeline, BINARY_FEATURES),
        (
            "categorical",
            original_categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ],
    verbose_feature_names_out=True,
)

original_model = Pipeline([
    ("preprocessor", original_preprocessor),
    ("regression", LinearRegression()),
])

original_model.fit(X_train_original, y_train_original)

original_train_predictions = original_model.predict(X_train_original)
original_test_predictions = original_model.predict(X_test_original)

original_train_metrics = calculate_metrics(
    y_train_original, original_train_predictions
)
original_test_metrics = calculate_metrics(
    y_test_original, original_test_predictions
)

print_metrics(
    "Original Quadratic Regression",
    original_train_metrics,
    original_test_metrics,
)

original_transformed = (
    original_model.named_steps["preprocessor"]
    .transform(X_train_original)
)
if hasattr(original_transformed, "toarray"):
    original_transformed = original_transformed.toarray()

original_rank = np.linalg.matrix_rank(original_transformed)
print(
    f"\nOriginal model design matrix rank: "
    f"{original_rank}/{original_transformed.shape[1]}"
)

original_metadata_columns = [
    c for c in ["id", GROUP, "offense", "defense"]
    if c in original_test_df.columns
]
original_metadata = (
    original_test_df[original_metadata_columns].copy()
)

original_coefficients = save_model_outputs(
    model=original_model,
    model_name="Original Quadratic Regression",
    model_dir=OUTPUT_DIR / "original_quadratic",
    X_train=X_train_original,
    X_test=X_test_original,
    y_train=y_train_original,
    y_test=y_test_original,
    train_predictions=original_train_predictions,
    test_predictions=original_test_predictions,
    train_metrics=original_train_metrics,
    test_metrics=original_test_metrics,
    test_metadata=original_metadata,
)


# =========================================================
# 5. QUADRATIC RIDGE REGRESSION V2
#    IMPORTANT: RECREATE THE V2 GROUP SHUFFLE SPLIT
# =========================================================

print("\n\nTuning Quadratic Ridge Regression with GroupKFold...")

# Match the v2 code: use all eligible rows and create a
# group-aware 80/20 split with random_state=42.
ridge_df = df.dropna(subset=[TARGET, GROUP]).copy()

X_all_ridge = ridge_df[FEATURES].copy()
y_all_ridge = ridge_df[TARGET].astype(float)
groups_all_ridge = ridge_df[GROUP]

ridge_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42,
)

ridge_train_idx, ridge_test_idx = next(
    ridge_splitter.split(
        X_all_ridge,
        y_all_ridge,
        groups=groups_all_ridge,
    )
)

X_train_ridge = X_all_ridge.iloc[ridge_train_idx].copy()
X_test_ridge = X_all_ridge.iloc[ridge_test_idx].copy()
y_train_ridge = y_all_ridge.iloc[ridge_train_idx].copy()
y_test_ridge = y_all_ridge.iloc[ridge_test_idx].copy()
groups_train_ridge = groups_all_ridge.iloc[ridge_train_idx].copy()
groups_test_ridge = groups_all_ridge.iloc[ridge_test_idx].copy()

print("\nRIDGE V2 SPLIT (GroupShuffleSplit, random_state=42)")
print("-" * 50)
print(f"Training observations: {len(X_train_ridge):,}")
print(f"Testing observations: {len(X_test_ridge):,}")
print(f"Training games: {groups_train_ridge.nunique()}")
print(f"Testing games: {groups_test_ridge.nunique()}")

# Match the v2 preprocessing exactly:
# numeric = median imputation -> scale -> polynomial -> scale again
ridge_numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler_before_polynomial", StandardScaler()),
    (
        "polynomial",
        PolynomialFeatures(degree=2, include_bias=False),
    ),
    ("scaler_after_polynomial", StandardScaler()),
])

ridge_binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
])

ridge_categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "onehot",
        OneHotEncoder(drop="first", handle_unknown="ignore"),
    ),
])

ridge_preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", ridge_numeric_pipeline, NUMERIC_FEATURES),
        ("binary", ridge_binary_pipeline, BINARY_FEATURES),
        ("categorical", ridge_categorical_pipeline, CATEGORICAL_FEATURES),
    ],
    remainder="drop",
)

ridge_pipeline = Pipeline([
    ("preprocessor", ridge_preprocessor),
    ("regression", Ridge()),
])

n_folds = min(5, groups_train_ridge.nunique())
if n_folds < 2:
    raise ValueError(
        "Not enough training games for grouped cross-validation."
    )

group_cv = GroupKFold(n_splits=n_folds)

parameter_grid = {
    "regression__alpha": RIDGE_ALPHAS,
}

grid_search = GridSearchCV(
    estimator=ridge_pipeline,
    param_grid=parameter_grid,
    scoring="neg_root_mean_squared_error",
    cv=group_cv,
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(
    X_train_ridge,
    y_train_ridge,
    groups=groups_train_ridge,
)

best_ridge_model = grid_search.best_estimator_
best_alpha = grid_search.best_params_["regression__alpha"]
best_cv_rmse = -grid_search.best_score_

print("\nBEST RIDGE MODEL")
print("-" * 40)
print(f"Best alpha: {best_alpha}")
print(f"Best grouped CV RMSE: {best_cv_rmse:.4f}")

ridge_train_predictions = best_ridge_model.predict(X_train_ridge)
ridge_test_predictions = best_ridge_model.predict(X_test_ridge)

ridge_train_metrics = calculate_metrics(
    y_train_ridge, ridge_train_predictions
)
ridge_test_metrics = calculate_metrics(
    y_test_ridge, ridge_test_predictions
)

print_metrics(
    "Quadratic Ridge Regression",
    ridge_train_metrics,
    ridge_test_metrics,
)

ridge_metadata_columns = [
    c for c in ["id", GROUP, "offense", "defense"]
    if c in ridge_df.columns
]
ridge_metadata = (
    ridge_df.iloc[ridge_test_idx][ridge_metadata_columns].copy()
)

ridge_coefficients = save_model_outputs(
    model=best_ridge_model,
    model_name="Quadratic Ridge Regression",
    model_dir=OUTPUT_DIR / "quadratic_ridge",
    X_train=X_train_ridge,
    X_test=X_test_ridge,
    y_train=y_train_ridge,
    y_test=y_test_ridge,
    train_predictions=ridge_train_predictions,
    test_predictions=ridge_test_predictions,
    train_metrics=ridge_train_metrics,
    test_metrics=ridge_test_metrics,
    test_metadata=ridge_metadata,
)


# =========================================================
# 6. SAVE SPLIT ASSIGNMENTS FOR BOTH EXPERIMENTS
# =========================================================

original_split_assignments = pd.DataFrame({
    "row_index": original_train_df.index.tolist()
    + original_test_df.index.tolist(),
    "experiment": "Original Quadratic Regression",
    "split": (
        ["train"] * len(original_train_df)
        + ["test"] * len(original_test_df)
    ),
})

ridge_split_assignments = pd.DataFrame({
    "row_index": (
        ridge_df.iloc[ridge_train_idx].index.tolist()
        + ridge_df.iloc[ridge_test_idx].index.tolist()
    ),
    "experiment": "Quadratic Ridge Regression v2",
    "split": (
        ["train"] * len(ridge_train_idx)
        + ["test"] * len(ridge_test_idx)
    ),
})

pd.concat(
    [original_split_assignments, ridge_split_assignments],
    ignore_index=True,
).to_csv(OUTPUT_DIR / "split_assignments.csv", index=False)


# =========================================================
# 7. FINAL COMPARISON
# =========================================================

comparison = pd.DataFrame([
    {
        "Model": "Original Quadratic Regression",
        "Train_R2": original_train_metrics["R_squared"],
        "Train_RMSE": original_train_metrics["RMSE"],
        "Train_MAE": original_train_metrics["MAE"],
        "Test_R2": original_test_metrics["R_squared"],
        "Test_RMSE": original_test_metrics["RMSE"],
        "Test_MAE": original_test_metrics["MAE"],
        "Best_Alpha": np.nan,
        "Best_CV_RMSE": np.nan,
        "Split": "Existing split column",
    },
    {
        "Model": "Quadratic Ridge Regression",
        "Train_R2": ridge_train_metrics["R_squared"],
        "Train_RMSE": ridge_train_metrics["RMSE"],
        "Train_MAE": ridge_train_metrics["MAE"],
        "Test_R2": ridge_test_metrics["R_squared"],
        "Test_RMSE": ridge_test_metrics["RMSE"],
        "Test_MAE": ridge_test_metrics["MAE"],
        "Best_Alpha": best_alpha,
        "Best_CV_RMSE": best_cv_rmse,
        "Split": "GroupShuffleSplit random_state=42",
    },
])

print("\n\n" + "=" * 100)
print("FINAL MODEL COMPARISON")
print("=" * 100)
print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False,
)

with open(
    OUTPUT_DIR / "model_comparison_summary.txt",
    "w",
    encoding="utf-8",
) as f:
    f.write("COLLEGE FOOTBALL PPA: QUADRATIC REGRESSION EXPERIMENTS\n")
    f.write("=" * 68 + "\n\n")
    f.write("ORIGINAL QUADRATIC REGRESSION\n")
    f.write("Split: existing split column\n")
    f.write(f"Training observations: {len(X_train_original)}\n")
    f.write(f"Testing observations: {len(X_test_original)}\n")
    f.write(f"Training games: {original_train_df[GROUP].nunique()}\n")
    f.write(f"Testing games: {original_test_df[GROUP].nunique()}\n")
    f.write(f"Design matrix rank: {original_rank}/{original_transformed.shape[1]}\n\n")

    for label, metrics in [
        ("Training", original_train_metrics),
        ("Testing", original_test_metrics),
    ]:
        f.write(f"{label} performance:\n")
        for metric, value in metrics.items():
            f.write(f"  {metric}: {value:.6f}\n")
        f.write("\n")

    f.write("\nQUADRATIC RIDGE REGRESSION V2\n")
    f.write("Split: GroupShuffleSplit(test_size=0.20, random_state=42)\n")
    f.write(f"Training observations: {len(X_train_ridge)}\n")
    f.write(f"Testing observations: {len(X_test_ridge)}\n")
    f.write(f"Training games: {groups_train_ridge.nunique()}\n")
    f.write(f"Testing games: {groups_test_ridge.nunique()}\n")
    f.write(f"Best alpha: {best_alpha}\n")
    f.write(f"Best grouped CV RMSE: {best_cv_rmse:.6f}\n\n")

    for label, metrics in [
        ("Training", ridge_train_metrics),
        ("Testing", ridge_test_metrics),
    ]:
        f.write(f"{label} performance:\n")
        for metric, value in metrics.items():
            f.write(f"  {metric}: {value:.6f}\n")
        f.write("\n")

    f.write("\nFINAL COMPARISON\n")
    f.write(comparison.to_string(index=False))


print("\n" + "=" * 68)
print("QUADRATIC REGRESSION EXPERIMENTS COMPLETED")
print("=" * 68)
print(f"All outputs saved to: {OUTPUT_DIR}")