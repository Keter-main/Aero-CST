"""
train_model.py
Trains AI/ML models (Deep Neural Network MLP and XGBoost) to predict
aerodynamic coefficients (Cl, Cd, Cm) from angle of attack (alpha),
Reynolds number (Re), and airfoil profile.
"""

import os
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (
    ALIGNED_POLARS_CSV,
    MLP_PIPELINE_MODEL,
    MODELS_DIR,
    OUTPUTS_DIR,
    XGB_BUNDLE_MODEL,
)

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor


def load_dataset(filepath=str(ALIGNED_POLARS_CSV)):
    """
    Loads and cleans the aligned airfoil polar dataset.
    Filters rows with valid Cl, Cd, and Cm.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset '{filepath}' not found. Please run 'python src/build_dataset.py' first."
        )

    df = pd.read_csv(filepath)
    # Drop rows missing any of the 3 key aerodynamic targets
    clean_df = df.dropna(subset=["cl", "cd", "cm"]).copy()
    print(f"Loaded {len(clean_df):,} complete rows from '{filepath}'")
    print(f"Unique airfoils: {clean_df['airfoil'].nunique()}")
    print(f"Reynolds range: {clean_df['reynolds'].min():,.0f} - {clean_df['reynolds'].max():,.0f}")
    print(f"Alpha range: {clean_df['alpha'].min():.2f}° to {clean_df['alpha'].max():.2f}°")
    return clean_df


def prepare_features(df):
    """
    Prepares feature matrix X and target matrix Y.
    Adds log-transformed Reynolds number for better linear/neural scaling.
    """
    df = df.copy()
    df["log_reynolds"] = np.log10(df["reynolds"])

    feature_cols = ["airfoil", "reynolds", "log_reynolds", "alpha"]
    target_cols = ["cl", "cd", "cm"]

    X = df[feature_cols]
    Y = df[target_cols]

    return X, Y, feature_cols, target_cols


def build_preprocessor(categorical_features, numeric_features):
    """
    Creates preprocessing pipeline:
    - One-Hot encoding for categorical airfoil designations
    - Standard scaling for continuous features (alpha, Re)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )
    return preprocessor


def evaluate_predictions(y_true, y_pred, target_names, model_name="Model"):
    """
    Calculates and prints R2, RMSE, and MAE for each aerodynamic target.
    """
    print(f"\n{'='*55}")
    print(f" EVALUATION RESULTS: {model_name}")
    print(f"{'='*55}")
    metrics = {}
    for i, target in enumerate(target_names):
        yt = y_true.iloc[:, i] if isinstance(y_true, pd.DataFrame) else y_true[:, i]
        yp = y_pred.iloc[:, i] if isinstance(y_pred, pd.DataFrame) else y_pred[:, i]

        r2 = r2_score(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        metrics[target] = {"R2": r2, "RMSE": rmse, "MAE": mae}

        print(f"Target: {target.upper():<3} | R²: {r2:.4f} | RMSE: {rmse:.5f} | MAE: {mae:.5f}")
    print(f"{'='*55}")
    return metrics


def train_mlp_neural_network(X_train, y_train, preprocessor):
    """
    Trains a Deep Multi-Layer Perceptron (MLP) Neural Network for multi-output regression.
    """
    print("\nTraining Deep Neural Network (MLPRegressor)...")
    mlp = MLPRegressor(
        hidden_layer_sizes=(256, 128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=64,
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False,
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", mlp)])
    pipeline.fit(X_train, y_train)
    return pipeline


def train_xgboost_models(X_train, y_train, preprocessor, target_names):
    """
    Trains dedicated XGBoost models for each target coefficient.
    """
    print("\nTraining XGBoost Regressors for Cl, Cd, Cm...")
    xgb_models = {}

    # Transform features once
    X_train_trans = preprocessor.fit_transform(X_train)

    for target in target_names:
        print(f"  -> Fitting XGBoost for {target.upper()}...")
        model = XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train_trans, y_train[target])
        xgb_models[target] = model

    return xgb_models, preprocessor


def plot_sample_polar(model_pipeline, df, sample_airfoil="SD7037 (B)", save_path="prediction_polar.png"):
    """
    Generates and saves a validation plot comparing true vs predicted polars for a sample airfoil.
    """
    sub = df[df["airfoil"] == sample_airfoil]
    if sub.empty:
        sample_airfoil = df["airfoil"].iloc[0]
        sub = df[df["airfoil"] == sample_airfoil]

    re_val = sub["reynolds"].median()
    sub_re = sub[np.isclose(sub["reynolds"], re_val, rtol=0.15)].sort_values(by="alpha")

    if len(sub_re) < 5:
        sub_re = sub.sort_values(by="alpha")

    # Generate fine alpha sweep for smooth model curve
    alpha_sweep = np.linspace(sub_re["alpha"].min(), sub_re["alpha"].max(), 100)
    sweep_df = pd.DataFrame({
        "airfoil": sample_airfoil,
        "reynolds": re_val,
        "log_reynolds": np.log10(re_val),
        "alpha": alpha_sweep,
    })

    y_pred = model_pipeline.predict(sweep_df)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Cl vs Alpha
    axes[0].scatter(sub_re["alpha"], sub_re["cl"], color="black", label="Wind Tunnel Data", s=30)
    axes[0].plot(alpha_sweep, y_pred[:, 0], color="crimson", lw=2, label="AI Model (MLP)")
    axes[0].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[0].set_ylabel("Lift Coefficient $C_l$")
    axes[0].set_title(f"Lift Curve: {sample_airfoil} (Re≈{re_val:,.0f})")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Cd vs Alpha
    axes[1].scatter(sub_re["alpha"], sub_re["cd"], color="black", label="Wind Tunnel Data", s=30)
    axes[1].plot(alpha_sweep, y_pred[:, 1], color="navy", lw=2, label="AI Model (MLP)")
    axes[1].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[1].set_ylabel("Drag Coefficient $C_d$")
    axes[1].set_title(f"Drag Curve: {sample_airfoil} (Re≈{re_val:,.0f})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Cl vs Cd (Drag Polar)
    axes[2].scatter(sub_re["cd"], sub_re["cl"], color="black", label="Wind Tunnel Data", s=30)
    axes[2].plot(y_pred[:, 1], y_pred[:, 0], color="forestgreen", lw=2, label="AI Model (MLP)")
    axes[2].set_xlabel("Drag Coefficient $C_d$")
    axes[2].set_ylabel("Lift Coefficient $C_l$")
    axes[2].set_title(f"Drag Polar: {sample_airfoil}")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"\n-> Saved validation plot to '{save_path}'")


def main():
    # 1. Load data
    df = load_dataset(str(ALIGNED_POLARS_CSV))
    X, Y, feature_cols, target_cols = prepare_features(df)

    # 2. Train / Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")

    # 3. Preprocessor
    cat_cols = ["airfoil"]
    num_cols = ["reynolds", "log_reynolds", "alpha"]
    preprocessor = build_preprocessor(cat_cols, num_cols)

    # 4. Train Deep Neural Network (MLP)
    mlp_pipeline = train_mlp_neural_network(X_train, y_train, preprocessor)
    y_pred_mlp = mlp_pipeline.predict(X_test)
    evaluate_predictions(y_test, y_pred_mlp, target_cols, model_name="Deep Neural Network (MLP)")

    # 5. Train XGBoost
    xgb_models, xgb_prep = train_xgboost_models(X_train, y_train, preprocessor, target_cols)
    X_test_trans = xgb_prep.transform(X_test)
    y_pred_xgb = np.column_stack([xgb_models[t].predict(X_test_trans) for t in target_cols])
    evaluate_predictions(y_test, y_pred_xgb, target_cols, model_name="XGBoost Ensemble")

    # 6. Save trained model artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    mlp_path = str(MLP_PIPELINE_MODEL)
    joblib.dump(mlp_pipeline, mlp_path)
    print(f"\n-> Saved Neural Network pipeline to '{mlp_path}'")

    xgb_path = str(XGB_BUNDLE_MODEL)
    joblib.dump({"models": xgb_models, "preprocessor": xgb_prep}, xgb_path)
    print(f"-> Saved XGBoost bundle to '{xgb_path}'")

    # 7. Generate Polar Curve Visualization
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    plot_sample_polar(mlp_pipeline, df, sample_airfoil="SD7037 (B)", save_path=str(OUTPUTS_DIR / "prediction_polar.png"))
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
