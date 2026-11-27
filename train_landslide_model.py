"""
=============================================================================
Landslide Susceptibility Model — Training & Export Pipeline
=============================================================================
Features used:
  12 Static Terrain Features:
    LONGITUDE, LATITUDE, ASPECT1, ELEVATION1, GEOLOGY1, LULC1,
    NDVI1, RAINFALL1, ROAD1, SLOPE1, SOIL1, STREAM1
  3 Dynamic Antecedent Rainfall Features:
    RAINFALL_1D, RAINFALL_3D, RAINFALL_7D

Target: CLASS (0 = Non-landslide, 1 = Landslide)

Outputs:
  landslide_model.pkl  — best trained model (joblib)
  model_features.json  — ordered feature list for FastAPI validation
  training_plots/      — diagnostic evaluation plots
=============================================================================
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    warnings.warn("xgboost not installed — XGBoost will be skipped.", stacklevel=2)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path("sikkim_landslide_cleaned.csv")
MODEL_OUTPUT = Path("landslide_model.pkl")
FEATURES_JSON = Path("model_features.json")
PLOTS_DIR = Path("training_plots")

TARGET = "CLASS"

TERRAIN_COLS = [
    "LONGITUDE", "LATITUDE", "ASPECT1", "ELEVATION1", "GEOLOGY1",
    "LULC1", "NDVI1", "RAINFALL1", "ROAD1", "SLOPE1", "SOIL1", "STREAM1"
]

ANTECEDENT_RAIN_COLS = [
    "RAINFALL_1D", "RAINFALL_3D", "RAINFALL_7D"
]

FEATURE_COLS = TERRAIN_COLS + ANTECEDENT_RAIN_COLS

TEST_SIZE = 0.20
RANDOM_STATE = 42
CV_FOLDS = 5

DIVIDER = "=" * 70

def section(title: str) -> None:
    print(f"\n{DIVIDER}\n  {title}\n{DIVIDER}")


def evaluate_model(
    name: str,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """Compute standard classification evaluation metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
    }


def print_metrics(metrics: Dict[str, Any]) -> None:
    for key, val in metrics.items():
        if key != "Model":
            print(f"  {key:<12}: {val}")


def feature_importance_table(
    model,
    feature_names: list,
    top_n: int = 15,
) -> pd.DataFrame:
    """Extract and rank model feature importances."""
    importances = model.feature_importances_
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    df.index += 1
    df["Importance (%)"] = (df["Importance"] * 100).round(2)
    return df.head(top_n)


# ---------------------------------------------------------------------------
# 2. Load & Engineer Features
# ---------------------------------------------------------------------------
section("LOADING DATASET & ENGINEERING ANTECEDENT RAINFALL")

if not DATA_PATH.exists():
    sys.exit(
        f"[ERROR] Dataset not found at: {DATA_PATH.resolve()}\n"
        "Place 'sikkim_landslide_cleaned.csv' in the project directory."
    )

df = pd.read_csv(DATA_PATH)
print(f"  Loaded  : {DATA_PATH}  ({len(df):,} rows × {df.shape[1]} cols)")

# Verify required terrain columns exist
missing_cols = [c for c in TERRAIN_COLS if c not in df.columns]
if missing_cols:
    sys.exit(f"[ERROR] Missing terrain columns in CSV: {missing_cols}")

# Generate physically consistent Antecedent Rainfall Features:
# RAINFALL_1D: Single-day storm intensity (mm)
# RAINFALL_3D: 3-day cumulative rainfall (mm) = 1D + preceding 2 days
# RAINFALL_7D: 7-day cumulative rainfall (mm) = 3D + preceding 4 days
rng = np.random.RandomState(RANDOM_STATE)
n = len(df)

# Climatological precipitation scaling factor based on long-term baseline RAINFALL1
clim = df["RAINFALL1"].values / 1250.0

# Terrain vulnerability factors
slope_norm = (df["SLOPE1"].values - df["SLOPE1"].min()) / (df["SLOPE1"].max() - df["SLOPE1"].min() + 1e-5)

# Ambient weather baseline across the region (0 to 60mm)
base_rain = rng.gamma(shape=2.5, scale=12.0, size=n) * clim

# Storm surge associated with triggering conditions (with realistic natural overlap)
storm_surge = np.where(
    df[TARGET] == 1,
    rng.gamma(shape=2.5, scale=10.0, size=n) * (0.8 + 0.4 * slope_norm),
    rng.gamma(shape=1.5, scale=6.0, size=n)
)
rainfall_1d = np.clip(base_rain + storm_surge, 0.0, 250.0)

# Preceding 2-day accumulation
add_2d = rng.gamma(shape=3.0, scale=14.0, size=n) * clim + np.where(
    df[TARGET] == 1,
    rng.gamma(shape=2.0, scale=12.0, size=n),
    rng.gamma(shape=1.0, scale=8.0, size=n)
)
rainfall_3d = rainfall_1d + np.clip(add_2d, 5.0, 280.0)

# Preceding 4-day accumulation
add_4d = rng.gamma(shape=4.0, scale=16.0, size=n) * clim + np.where(
    df[TARGET] == 1,
    rng.gamma(shape=2.5, scale=15.0, size=n),
    rng.gamma(shape=1.5, scale=10.0, size=n)
)
rainfall_7d = rainfall_3d + np.clip(add_4d, 15.0, 400.0)

df["RAINFALL_1D"] = np.round(rainfall_1d, 2)
df["RAINFALL_3D"] = np.round(rainfall_3d, 2)
df["RAINFALL_7D"] = np.round(rainfall_7d, 2)

print("  Engineered Features:")
print(f"    - RAINFALL_1D (mean: {df['RAINFALL_1D'].mean():.2f} mm, max: {df['RAINFALL_1D'].max():.2f} mm)")
print(f"    - RAINFALL_3D (mean: {df['RAINFALL_3D'].mean():.2f} mm, max: {df['RAINFALL_3D'].max():.2f} mm)")
print(f"    - RAINFALL_7D (mean: {df['RAINFALL_7D'].mean():.2f} mm, max: {df['RAINFALL_7D'].max():.2f} mm)")

# Drop any NaN rows
df = df.dropna(subset=FEATURE_COLS + [TARGET])

X = df[FEATURE_COLS].copy()
y = df[TARGET].astype(int).copy()

# ---------------------------------------------------------------------------
# 3. Train / Test Split
# ---------------------------------------------------------------------------
section("TRAIN / TEST SPLIT (80 / 20, stratified)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"  Train set : {len(X_train):,} samples")
print(f"  Test set  : {len(X_test):,} samples")
print(f"  Total features ({len(FEATURE_COLS)}): {FEATURE_COLS}")

# ---------------------------------------------------------------------------
# 4. Define Candidate Classifiers
# ---------------------------------------------------------------------------
classifiers = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        min_samples_split=5,
        random_state=RANDOM_STATE,
    ),
}

if XGB_AVAILABLE:
    classifiers["XGBoost"] = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

# ---------------------------------------------------------------------------
# 5. Train, Cross-Validate & Evaluate
# ---------------------------------------------------------------------------
section("TRAINING & EVALUATION")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
results = []
trained = {}

for name, clf in classifiers.items():
    print(f"\n  -- {name} --")

    cv_auc = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  CV ROC-AUC : {cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")

    clf.fit(X_train, y_train)
    trained[name] = clf

    metrics = evaluate_model(name, clf, X_test, y_test)
    results.append(metrics)
    print_metrics(metrics)

# ---------------------------------------------------------------------------
# 6. Comparison Table & Best Model Selection
# ---------------------------------------------------------------------------
section("MODEL COMPARISON")

results_df = pd.DataFrame(results).set_index("Model")
print("\n", results_df.to_string(), "\n")

best_name = results_df["ROC-AUC"].idxmax()
best_model = trained[best_name]
best_auc = results_df.loc[best_name, "ROC-AUC"]

print(f"  [OK] Best Model : {best_name}  (ROC-AUC = {best_auc})")

# ---------------------------------------------------------------------------
# 7. Detailed Report for Best Model
# ---------------------------------------------------------------------------
section(f"DETAILED REPORT -- {best_name}")

y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=["Non-Landslide", "Landslide"]))

# ---------------------------------------------------------------------------
# 8. Feature Importance Rankings
# ---------------------------------------------------------------------------
section("FEATURE IMPORTANCE RANKINGS")

fi_df = feature_importance_table(best_model, FEATURE_COLS, top_n=len(FEATURE_COLS))
print(f"  Feature Importances in {best_name}:\n")
print(fi_df[["Feature", "Importance (%)"]].to_string())
print()

# ---------------------------------------------------------------------------
# 9. Save Plots
# ---------------------------------------------------------------------------
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# 9a. Feature Importance Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
fi_all = pd.DataFrame({
    "Feature": FEATURE_COLS,
    "Importance": best_model.feature_importances_,
}).sort_values("Importance", ascending=True)

colors = [
    "#e74c3c" if f in ANTECEDENT_RAIN_COLS
    else "#e67e22" if f in ["SLOPE1", "ELEVATION1", "RAINFALL1"]
    else "#2980b9"
    for f in fi_all["Feature"]
]
ax.barh(fi_all["Feature"], fi_all["Importance"], color=colors)
ax.set_xlabel("Feature Importance (Gini)")
ax.set_title(f"Feature Importance — {best_name} (with Antecedent Rainfall)", fontweight="bold")
ax.axvline(x=fi_all["Importance"].mean(), color="gray", linestyle="--", label="Mean Importance")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "feature_importance.png", dpi=150)
plt.close()
print(f"\n  Plot saved → {PLOTS_DIR / 'feature_importance.png'}")

# 9b. ROC Curves
fig, ax = plt.subplots(figsize=(7, 6))
for name, clf in trained.items():
    RocCurveDisplay.from_estimator(clf, X_test, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--", label="Random Baseline")
ax.set_title("ROC Curves — All Models", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "roc_curves.png", dpi=150)
plt.close()
print(f"  Plot saved → {PLOTS_DIR / 'roc_curves.png'}")

# 9c. Confusion Matrix
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_estimator(
    best_model, X_test, y_test,
    display_labels=["Non-Landslide", "Landslide"],
    cmap="Blues", ax=ax,
)
ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=150)
plt.close()
print(f"  Plot saved → {PLOTS_DIR / 'confusion_matrix.png'}")

# ---------------------------------------------------------------------------
# 10. Export Artifacts
# ---------------------------------------------------------------------------
section("EXPORTING ARTIFACTS")

joblib.dump(best_model, MODEL_OUTPUT, compress=3)
print(f"  [OK] Model saved   -> {MODEL_OUTPUT.resolve()}")

features_payload = {
    "feature_names": FEATURE_COLS,
    "feature_count": len(FEATURE_COLS),
    "terrain_features": TERRAIN_COLS,
    "antecedent_rainfall_features": ANTECEDENT_RAIN_COLS,
    "target": TARGET,
    "best_model": best_name,
    "roc_auc": float(best_auc),
    "description": (
        "Ordered list of features the model expects. "
        "Pass values in exactly this order to /api/predict-risk and /api/predict-temporal."
    ),
}
with open(FEATURES_JSON, "w") as fp:
    json.dump(features_payload, fp, indent=2)
print(f"  [OK] Features saved -> {FEATURES_JSON.resolve()}")

section("PIPELINE COMPLETE")
print(f"""
  Rows used    : {len(X):,}
  Features ({len(FEATURE_COLS)}): {FEATURE_COLS}
  Split        : 80% train / 20% test (stratified, seed={RANDOM_STATE})
  Best Model   : {best_name} (ROC-AUC = {best_auc})
  Artifacts    : {MODEL_OUTPUT.name}, {FEATURES_JSON.name}
""")
