"""
train_cst_surrogate.py
Extracts 8 CST (Class-Shape Transformation) parameters from airfoil coordinates,
combines them with experimental polar wind tunnel data, and trains
high-fidelity XGBoost aerodynamic surrogate models:
    (CST_1..8, Reynolds, Alpha) -> (Cl, Cd, Cm, L/D)
"""

import os
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cst_airfoil import fit_cst_from_file, generate_cst_coordinates
from src.paths import (
    ALIGNED_POLARS_CSV,
    COORD_DIR,
    FEATURES_CST_CSV,
    MODELS_DIR,
    CST_SURROGATE_MODEL,
    GEOM_SURROGATE_MODEL,
    PROCESSED_DATA_DIR,
)


def match_models_to_cst(polar_df, coord_dir=str(COORD_DIR)):
    """
    Matches test airfoils in the polar dataset to .dat files and fits 8 CST parameters.
    """
    dat_files = {
        f.lower().replace(".dat", ""): os.path.join(coord_dir, f)
        for f in os.listdir(coord_dir)
        if f.endswith(".dat")
    }

    aliases = {
        "naca2414": "n2414",
        "ch10t": "ch10sm",
        "ch10": "ch10sm",
    }

    def resolve(code, airfoil):
        c = code.lower()
        if c in aliases and aliases[c] in dat_files:
            return dat_files[aliases[c]]
        if c in dat_files:
            return dat_files[c]
        m = re.match(r"([a-z]+[0-9]+|[0-9]+[a-z]+|[a-z]+)", c)
        if m and m.group(1) in dat_files:
            return dat_files[m.group(1)]
        a = re.sub(r"[^a-zA-Z0-9]", "", airfoil).lower()
        if a in aliases and aliases[a] in dat_files:
            return dat_files[aliases[a]]
        if a in dat_files:
            return dat_files[a]
        for k, p in dat_files.items():
            if k in a or a in k:
                return p
        return None

    cst_map = {}
    unique_models = polar_df[["model_code", "airfoil"]].drop_duplicates().values

    for code, air in unique_models:
        path = resolve(code, air)
        if path:
            cst = fit_cst_from_file(path)
            if cst is not None and len(cst) == 8:
                cst_map[code] = cst

    print(f"Matched & fitted 8 CST coefficients for {len(cst_map)} of {len(unique_models)} airfoil models.")
    return cst_map


def build_cst_dataset():
    """
    Loads polar dataset, joins with fitted 8 CST parameters,
    and returns a clean, fully-annotated DataFrame.
    """
    polar_df = pd.read_csv(ALIGNED_POLARS_CSV).dropna(subset=["cl", "cd", "cm"])
    cst_map = match_models_to_cst(polar_df)

    rows = []
    for _, r in polar_df.iterrows():
        code = r["model_code"]
        if code in cst_map:
            cst = cst_map[code]
            reynolds = float(r["reynolds"])
            alpha = float(r["alpha"])

            # Compute physical reference metrics
            _, _, _, _, metrics = generate_cst_coordinates(cst, n_points=100)

            rows.append({
                "airfoil": r["airfoil"],
                "model_code": code,
                "cst_1": cst[0],
                "cst_2": cst[1],
                "cst_3": cst[2],
                "cst_4": cst[3],
                "cst_5": cst[4],
                "cst_6": cst[5],
                "cst_7": cst[6],
                "cst_8": cst[7],
                "t_max": metrics["t_max"],
                "x_t": metrics["x_t"],
                "c_max": metrics["c_max"],
                "x_c": metrics["x_c"],
                "reynolds": reynolds,
                "log_reynolds": np.log10(reynolds),
                "inv_sqrt_re": 1.0 / np.sqrt(reynolds),
                "alpha": alpha,
                "alpha_sq": alpha**2,
                "cl": float(r["cl"]),
                "cd": float(r["cd"]),
                "cm": float(r["cm"]),
                "ld": float(r["cl"] / r["cd"]) if float(r["cd"]) > 0 else np.nan,
            })

    df = pd.DataFrame(rows)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    df.to_csv(FEATURES_CST_CSV, index=False)
    print(f"Saved CST-annotated aerodynamic dataset: '{FEATURES_CST_CSV}' ({len(df):,} rows)")
    return df


def engineer_cst_features(cst_matrix, reynolds, alpha):
    """
    Vectorized aerodynamic feature engineering based on 8 CST parameters.
    """
    cst_matrix = np.asarray(cst_matrix, dtype=float)
    if cst_matrix.ndim == 1:
        cst_matrix = cst_matrix.reshape(1, -1)

    reynolds = np.asarray(reynolds, dtype=float).reshape(-1, 1)
    alpha = np.asarray(alpha, dtype=float).reshape(-1, 1)

    log_re = np.log10(reynolds)
    inv_sqrt_re = 1.0 / np.sqrt(reynolds)
    alpha_sq = alpha**2

    # CST physics interaction terms:
    # Camber proxy ~ (CST_upper + CST_lower)
    camber_proxy = (cst_matrix[:, 4:8] + cst_matrix[:, 0:4])
    # Thickness proxy ~ (CST_upper - CST_lower)
    thick_proxy = (cst_matrix[:, 4:8] - cst_matrix[:, 0:4])

    cam_alpha = camber_proxy[:, [0, 1]] * alpha
    thick_alpha = thick_proxy[:, [0, 1]] * alpha

    features = np.column_stack([
        cst_matrix,        # 8 CST weights
        reynolds,          # Re
        log_re,            # log10(Re)
        inv_sqrt_re,       # 1/sqrt(Re)
        alpha,             # Alpha
        alpha_sq,          # Alpha^2
        cam_alpha,         # Camber-alpha coupling
        thick_alpha,       # Thickness-alpha coupling
    ])
    return features


def train_surrogate_models(df):
    """
    Trains XGBoost surrogate models for Cl, Cd, and Cm conditioned on 8 CST parameters.
    """
    cst_cols = [f"cst_{i}" for i in range(1, 9)]
    cst_data = df[cst_cols].values
    reynolds = df["reynolds"].values
    alpha = df["alpha"].values

    x_features = engineer_cst_features(cst_data, reynolds, alpha)

    targets = {
        "cl": df["cl"].values,
        "cd": df["cd"].values,
        "cm": df["cm"].values,
    }

    # Group split by airfoil to prevent data leakage across AoA sweeps
    unique_airfoils = df["airfoil"].unique()
    train_airfoils, test_airfoils = train_test_split(unique_airfoils, test_size=0.15, random_state=42)

    train_mask = df["airfoil"].isin(train_airfoils).values
    test_mask = df["airfoil"].isin(test_airfoils).values

    x_train, x_test = x_features[train_mask], x_features[test_mask]

    models = {}
    metrics_summary = {}

    print("\n" + "=" * 65)
    print("  8-PARAMETER CST SURROGATE MODEL EVALUATION (HELD-OUT AIRFOILS)")
    print("=" * 65)

    params = {
        "cl": {"n_estimators": 500, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85},
        "cd": {"n_estimators": 500, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85},
        "cm": {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05, "subsample": 0.85, "colsample_bytree": 0.85},
    }

    for target_name, y_all in targets.items():
        y_train, y_test = y_all[train_mask], y_all[test_mask]

        model = XGBRegressor(
            **params[target_name],
            random_state=42,
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        models[target_name] = model

        y_pred = model.predict(x_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        metrics_summary[target_name] = {"r2": r2, "rmse": rmse, "mae": mae}
        print(f"Target: {target_name.upper():<3} | R² = {r2:.4f} | RMSE = {rmse:.5f} | MAE = {mae:.5f}")

    print("=" * 65)

    bundle = {
        "model_type": "cst_surrogate_v2",
        "models": models,
        "metrics": metrics_summary,
        "feature_names": [
            "cst_1", "cst_2", "cst_3", "cst_4", "cst_5", "cst_6", "cst_7", "cst_8",
            "reynolds", "log_re", "inv_sqrt_re", "alpha", "alpha_sq",
            "cam_alpha_0", "cam_alpha_1", "thick_alpha_0", "thick_alpha_1",
        ],
    }

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(bundle, CST_SURROGATE_MODEL)
    # Also save as airfoil_geometry_surrogate.pkl so existing scripts can use CST seamlessly
    joblib.dump(bundle, GEOM_SURROGATE_MODEL)
    print(f"-> Successfully trained and saved CST surrogate models to '{CST_SURROGATE_MODEL}'")
    return bundle


if __name__ == "__main__":
    print("1. Extracting 8 CST coefficients and building training dataset...")
    df = build_cst_dataset()
    print("\n2. Training AI surrogate models mapping 8 CST parameters to aerodynamics...")
    train_surrogate_models(df)
