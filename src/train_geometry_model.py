"""
train_geometry_model.py
Extracts physical airfoil shape parameters (t_max, x_t, c_max, x_c) from
coordinate files, combines them with wind tunnel aerodynamic data, and trains
a forward surrogate AI model mapping:
    (Geometry, Reynolds, Alpha) -> (Cl, Cd, Cm, L/D)
"""

import os
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import (
    ALIGNED_POLARS_CSV,
    COORD_DIR,
    FEATURES_GEOMETRY_CSV,
    GEOM_SURROGATE_MODEL,
    MODELS_DIR,
    PROCESSED_DATA_DIR,
)


def extract_shape_parameters(dat_filepath):
    """
    Parses a Selig-format .dat airfoil coordinate file and extracts:
    - t_max: maximum thickness ratio (t/c)
    - x_t: chordwise location of maximum thickness (x/c)
    - c_max: maximum camber ratio (c/c)
    - x_c: chordwise location of maximum camber (x/c)
    """
    try:
        coords = np.loadtxt(dat_filepath, skiprows=1)
        if len(coords) < 10:
            return None

        # Separate upper and lower surfaces at leading edge (minimum x)
        le_idx = int(np.argmin(coords[:, 0]))
        upper = coords[: le_idx + 1]
        lower = coords[le_idx:]

        # Sort each surface from LE (0) to TE (1)
        upper = upper[np.argsort(upper[:, 0])]
        lower = lower[np.argsort(lower[:, 0])]

        x_grid = np.linspace(0.005, 0.995, 200)
        f_u = interp1d(upper[:, 0], upper[:, 1], kind="linear", fill_value="extrapolate")
        f_l = interp1d(lower[:, 0], lower[:, 1], kind="linear", fill_value="extrapolate")

        yu = f_u(x_grid)
        yl = f_l(x_grid)

        thickness = yu - yl
        camber = (yu + yl) / 2.0

        t_max = float(np.max(thickness))
        x_t = float(x_grid[np.argmax(thickness)])
        c_max = float(np.max(camber))
        x_c = float(x_grid[np.argmax(camber)])

        # Basic physical sanity check
        if 0.01 <= t_max <= 0.35 and -0.05 <= c_max <= 0.20:
            return {
                "t_max": t_max,
                "x_t": x_t,
                "c_max": c_max,
                "x_c": x_c,
            }
    except Exception:
        pass
    return None


def match_models_to_coordinates(df, coord_dir=str(COORD_DIR)):
    """
    Matches test airfoils in the polar dataset to .dat files in the coordinate directory.
    """
    dat_files = {
        f.lower().replace(".dat", ""): os.path.join(coord_dir, f)
        for f in os.listdir(coord_dir)
        if f.endswith(".dat")
    }

    # Manual alias mappings for known designation differences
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

    geo_map = {}
    unique_models = df[["model_code", "airfoil"]].drop_duplicates().values
    for code, air in unique_models:
        path = resolve(code, air)
        if path:
            geo = extract_shape_parameters(path)
            if geo:
                geo_map[code] = geo

    print(f"Matched {len(geo_map)} of {len(unique_models)} airfoil models to geometric shapes.")
    return geo_map


def build_geometry_dataset():
    """
    Loads aligned polars, annotates them with physical shape parameters,
    and returns a combined DataFrame.
    """
    polar_df = pd.read_csv(ALIGNED_POLARS_CSV).dropna(subset=["cl", "cd", "cm"])
    geo_map = match_models_to_coordinates(polar_df)

    rows = []
    for _, r in polar_df.iterrows():
        code = r["model_code"]
        if code in geo_map:
            g = geo_map[code]
            reynolds = float(r["reynolds"])
            alpha = float(r["alpha"])
            t_max = float(g["t_max"])
            c_max = float(g["c_max"])

            rows.append({
                "airfoil": r["airfoil"],
                "model_code": code,
                "t_max": t_max,
                "x_t": float(g["x_t"]),
                "c_max": c_max,
                "x_c": float(g["x_c"]),
                "reynolds": reynolds,
                "log_reynolds": np.log10(reynolds),
                "inv_sqrt_re": 1.0 / np.sqrt(reynolds),
                "alpha": alpha,
                "alpha_sq": alpha**2,
                "cam_alpha": c_max * alpha,
                "thick_alpha": t_max * alpha,
                "cl": float(r["cl"]),
                "cd": float(r["cd"]),
                "cm": float(r["cm"]),
                "ld": float(r["cl"] / r["cd"]) if float(r["cd"]) > 0 else np.nan,
            })

    geo_df = pd.DataFrame(rows)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    geo_df.to_csv(FEATURES_GEOMETRY_CSV, index=False)
    print(f"Saved geometry-annotated dataset: '{FEATURES_GEOMETRY_CSV}' ({len(geo_df):,} rows)")
    return geo_df


def engineer_features(t_max, x_t, c_max, x_c, reynolds, alpha):
    """
    Vectorized aerodynamic feature engineering for surrogate model inference.
    """
    t_max = np.asarray(t_max, dtype=float)
    x_t = np.asarray(x_t, dtype=float)
    c_max = np.asarray(c_max, dtype=float)
    x_c = np.asarray(x_c, dtype=float)
    reynolds = np.asarray(reynolds, dtype=float)
    alpha = np.asarray(alpha, dtype=float)

    log_re = np.log10(reynolds)
    inv_sqrt_re = 1.0 / np.sqrt(reynolds)
    alpha_sq = alpha**2
    cam_alpha = c_max * alpha
    thick_alpha = t_max * alpha

    features = np.column_stack([
        t_max,
        x_t,
        c_max,
        x_c,
        reynolds,
        log_re,
        inv_sqrt_re,
        alpha,
        alpha_sq,
        cam_alpha,
        thick_alpha,
    ])
    return features


FEATURE_COLS = [
    "t_max",
    "x_t",
    "c_max",
    "x_c",
    "reynolds",
    "log_reynolds",
    "inv_sqrt_re",
    "alpha",
    "alpha_sq",
    "cam_alpha",
    "thick_alpha",
]


def train_surrogate_models(df):
    """
    Trains dedicated high-accuracy XGBoost models for Cl, Cd, and Cm
    conditioned on physical geometry and aerodynamic scaling features.
    """
    target_cols = ["cl", "cd", "cm"]

    X = df[FEATURE_COLS]
    Y = df[target_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    models = {}
    metrics = {}
    print("\n" + "=" * 55)
    print(" GEOMETRY SURROGATE MODEL EVALUATION")
    print("=" * 55)

    params = {
        "cl": {"n_estimators": 600, "max_depth": 6, "learning_rate": 0.07},
        "cd": {"n_estimators": 700, "max_depth": 6, "learning_rate": 0.08},
        "cm": {"n_estimators": 500, "max_depth": 6, "learning_rate": 0.06},
    }

    for target in target_cols:
        cfg = params[target]
        model = XGBRegressor(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train[target])
        preds = model.predict(X_test)

        r2 = float(r2_score(y_test[target], preds))
        rmse = float(np.sqrt(mean_squared_error(y_test[target], preds)))
        mae = float(mean_absolute_error(y_test[target], preds))

        metrics[target] = {"R2": r2, "RMSE": rmse, "MAE": mae}
        print(f"Target: {target.upper():<3} | R²: {r2:.4f} | RMSE: {rmse:.5f} | MAE: {mae:.5f}")
        models[target] = model

    print("=" * 55)

    os.makedirs(MODELS_DIR, exist_ok=True)
    bundle_path = str(GEOM_SURROGATE_MODEL)
    bundle = {
        "models": models,
        "feature_cols": FEATURE_COLS,
        "target_cols": target_cols,
        "metrics": metrics,
        "bounds": {
            "t_max": (float(df["t_max"].min()), float(df["t_max"].max())),
            "x_t": (float(df["x_t"].min()), float(df["x_t"].max())),
            "c_max": (float(df["c_max"].min()), float(df["c_max"].max())),
            "x_c": (float(df["x_c"].min()), float(df["x_c"].max())),
            "reynolds": (float(df["reynolds"].min()), float(df["reynolds"].max())),
            "alpha": (float(df["alpha"].min()), float(df["alpha"].max())),
        },
    }
    joblib.dump(bundle, bundle_path)
    print(f"-> Saved geometry surrogate model bundle to '{bundle_path}'")
    return bundle


def main():
    print("1. Extracting geometric parameters from coordinate files...")
    df = build_geometry_dataset()
    print("\n2. Training AI surrogate models mapping geometry to aerodynamics...")
    train_surrogate_models(df)
    print("\nSurrogate model training complete.")


if __name__ == "__main__":
    main()

