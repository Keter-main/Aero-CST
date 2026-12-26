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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import VotingRegressor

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


def is_clean_wind_tunnel_comment(comment):
    """
    Filters out wind-tunnel runs with physical modifications not represented in the
    clean .dat coordinates (non-zero flaps, Gurney flaps, boundary-layer trips,
    vortex generators, tape/surface coverings, reflexed flaps, or flagged bad data).
    """
    s = str(comment).lower()
    bad_keywords = [
        "trip", "zig", "gurney", "vg", "vortex", "rough",
        "tape", "covering", "incorrect", "tab", "turbulator", "reflex",
    ]
    if any(k in s for k in bad_keywords):
        return False
    flaps = re.findall(r"flap\s*=\s*([-+]?\d*\.?\d+)", s)
    for f_val in flaps:
        if abs(float(f_val)) > 1e-6:
            return False
    return True


def build_cst_dataset():
    """
    Loads polar dataset, filters to clean unmodified airfoil configurations matching
    the .dat geometry, joins with fitted 8 CST parameters, and returns a clean DataFrame.
    """
    polar_df = pd.read_csv(ALIGNED_POLARS_CSV).dropna(subset=["cl", "cd", "cm"])
    clean_mask = polar_df["comment"].apply(is_clean_wind_tunnel_comment)
    removed = int((~clean_mask).sum())
    polar_df = polar_df[clean_mask].copy()
    print(
        f"Filtered to clean unmodified configurations: {len(polar_df):,} rows "
        f"({polar_df['model_code'].nunique()} models, {polar_df['airfoil'].nunique()} airfoils; "
        f"excluded {removed:,} flapped/tripped/modified rows)."
    )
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


def _build_smooth_ensemble(seeds=(11, 22, 33, 42, 77)):
    """Creates a 5-seed bagged ensemble of smooth tanh MLPs with StandardScaler."""
    estimators = []
    for i, seed in enumerate(seeds):
        pipe = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(128, 128, 64),
                activation="tanh",
                solver="adam",
                alpha=0.1,
                max_iter=600,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=seed,
            ),
        )
        estimators.append((f"mlp_{i}", pipe))
    return VotingRegressor(estimators=estimators)


def train_surrogate_models(df):
    """
    Evaluates via 5-fold GroupKFold (unseen airfoils) and trains the final 5-seed
    smooth tanh MLP ensemble for Cl, log(Cd), and Cm conditioned on 8 CST parameters.
    """
    cst_cols = [f"cst_{i}" for i in range(1, 9)]
    cst_data = df[cst_cols].values
    reynolds = df["reynolds"].values
    alpha = df["alpha"].values

    x_features = engineer_cst_features(cst_data, reynolds, alpha)
    groups = df["airfoil"].values

    targets = {
        "cl": df["cl"].values,
        "cd": df["cd"].values,
        "cm": df["cm"].values,
    }

    gkf = GroupKFold(n_splits=5)
    models = {}
    metrics_summary = {}

    print("\n" + "=" * 70)
    print("  8-PARAMETER CST SMOOTH ENSEMBLE EVALUATION (5-FOLD UNSEEN AIRFOILS)")
    print("=" * 70)

    for target_name, y_all in targets.items():
        fold_r2, fold_rmse, fold_mae = [], [], []
        cruise_mae = []

        for tr_idx, te_idx in gkf.split(x_features, y_all, groups):
            y_tr = np.log(np.maximum(y_all[tr_idx], 1e-4)) if target_name == "cd" else y_all[tr_idx]
            cv_model = _build_smooth_ensemble()
            cv_model.fit(x_features[tr_idx], y_tr)
            y_pred = cv_model.predict(x_features[te_idx])
            if target_name == "cd":
                y_pred = np.exp(y_pred)
                cruise_mask = y_all[te_idx] <= 0.04
                if np.any(cruise_mask):
                    cruise_mae.append(mean_absolute_error(y_all[te_idx][cruise_mask], y_pred[cruise_mask]))

            fold_r2.append(r2_score(y_all[te_idx], y_pred))
            fold_rmse.append(np.sqrt(mean_squared_error(y_all[te_idx], y_pred)))
            fold_mae.append(mean_absolute_error(y_all[te_idx], y_pred))

        r2 = float(np.mean(fold_r2))
        rmse = float(np.mean(fold_rmse))
        mae = float(np.mean(fold_mae))
        metrics_summary[target_name] = {"r2": r2, "rmse": rmse, "mae": mae}
        extra = f" | Cruise(<=0.04) MAE = {np.mean(cruise_mae):.5f}" if cruise_mae else ""
        print(f"Target: {target_name.upper():<3} | 5-Fold R² = {r2:.4f} | RMSE = {rmse:.5f} | MAE = {mae:.5f}{extra}")

        # Fit final deployed ensemble on 100% of clean airfoils
        y_full = np.log(np.maximum(y_all, 1e-4)) if target_name == "cd" else y_all
        final_model = _build_smooth_ensemble()
        final_model.fit(x_features, y_full)
        models[target_name] = final_model

    print("=" * 70)

    # Extract real airfoil CST manifold statistics for shape regularization
    unique_airfoil_df = df[["airfoil"] + cst_cols + ["t_max", "c_max"]].drop_duplicates(subset=["airfoil"])
    cst_manifold = unique_airfoil_df[cst_cols].values.astype(float)
    cst_mean = np.mean(cst_manifold, axis=0)
    cst_cov = np.cov(cst_manifold, rowvar=False) + np.eye(8) * 1e-4
    cst_cov_inv = np.linalg.inv(cst_cov)

    q_low = np.percentile(cst_manifold, 1, axis=0)
    q_high = np.percentile(cst_manifold, 99, axis=0)
    pad = 0.03
    cst_bounds = [(float(l - pad), float(h + pad)) for l, h in zip(q_low, q_high)]

    bundle = {
        "model_type": "cst_surrogate_v3",
        "log_cd": True,
        "models": models,
        "metrics": metrics_summary,
        "cv_scheme": "5-fold GroupKFold by airfoil (clean unmodified profiles)",
        "n_train_rows": int(len(df)),
        "n_train_airfoils": int(len(unique_airfoil_df)),
        "cst_manifold": cst_manifold,
        "cst_airfoil_names": unique_airfoil_df["airfoil"].tolist(),
        "cst_t_max": unique_airfoil_df["t_max"].values.astype(float),
        "cst_c_max": unique_airfoil_df["c_max"].values.astype(float),
        "cst_mean": cst_mean,
        "cst_cov_inv": cst_cov_inv,
        "cst_bounds": cst_bounds,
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
    print(f"-> Successfully trained and saved CST-v3 smooth surrogate models to '{CST_SURROGATE_MODEL}'")
    return bundle


if __name__ == "__main__":
    print("1. Extracting 8 CST coefficients and building training dataset...")
    df = build_cst_dataset()
    print("\n2. Training AI surrogate models mapping 8 CST parameters to aerodynamics...")
    train_surrogate_models(df)
