"""
predict.py
Inference tool for Airfoil AI Aerodynamics.
Supports three prediction modes:
  1. Designated Airfoil Mode: Specify named profile (e.g., --airfoil "SD7037 (B)").
  2. Direct Geometry Mode: Specify shape parameters (--geom --t_max 0.12 --c_max 0.04).
  3. Coordinate File Mode: Specify a Selig .dat file (--dat "optimized_airfoil.dat").

Evaluates Cl, Cd, Cm, and L/D for single operating points or sweeps full polar curves.
"""

import os
import sys
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import GEOM_SURROGATE_MODEL, MLP_PIPELINE_MODEL, XGB_BUNDLE_MODEL


def extract_shape_parameters(dat_filepath):
    """Parses a Selig-format .dat file and extracts t_max, x_t, c_max, x_c."""
    coords = np.loadtxt(dat_filepath, skiprows=1)
    le_idx = int(np.argmin(coords[:, 0]))
    upper = coords[: le_idx + 1]
    lower = coords[le_idx:]
    upper = upper[np.argsort(upper[:, 0])]
    lower = lower[np.argsort(lower[:, 0])]

    x_grid = np.linspace(0.005, 0.995, 200)
    f_u = interp1d(upper[:, 0], upper[:, 1], kind="linear", fill_value="extrapolate")
    f_l = interp1d(lower[:, 0], lower[:, 1], kind="linear", fill_value="extrapolate")
    yu = f_u(x_grid)
    yl = f_l(x_grid)
    thickness = yu - yl
    camber = (yu + yl) / 2.0

    return {
        "t_max": float(np.max(thickness)),
        "x_t": float(x_grid[np.argmax(thickness)]),
        "c_max": float(np.max(camber)),
        "x_c": float(x_grid[np.argmax(camber)]),
    }


def engineer_features(t_max, x_t, c_max, x_c, reynolds, alpha):
    """Vectorized feature engineering matching geometry surrogate model."""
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


def load_model(model_type="mlp"):
    """Loads designated model artifact or geometry surrogate bundle."""
    if model_type == "mlp":
        return joblib.load(MLP_PIPELINE_MODEL), "mlp"
    elif model_type == "xgb":
        return joblib.load(XGB_BUNDLE_MODEL), "xgb"
    elif model_type == "geom":
        return joblib.load(GEOM_SURROGATE_MODEL), "geom"
    else:
        raise ValueError(f"Unknown model type '{model_type}'. Choose 'mlp', 'xgb', or 'geom'.")


def predict_point_designated(model_obj, model_type, airfoil, reynolds, alpha):
    """Predicts Cl, Cd, Cm for a named airfoil."""
    df_in = pd.DataFrame({
        "airfoil": [airfoil],
        "reynolds": [float(reynolds)],
        "log_reynolds": [np.log10(float(reynolds))],
        "alpha": [float(alpha)],
    })

    if model_type == "mlp":
        preds = model_obj.predict(df_in)[0]
        cl, cd, cm = preds[0], preds[1], preds[2]
    else:
        xgb_models = model_obj["models"]
        prep = model_obj["preprocessor"]
        X_trans = prep.transform(df_in)
        cl = xgb_models["cl"].predict(X_trans)[0]
        cd = xgb_models["cd"].predict(X_trans)[0]
        cm = xgb_models["cm"].predict(X_trans)[0]

    cd = max(cd, 0.0035)
    return {
        "airfoil": airfoil,
        "reynolds": reynolds,
        "alpha": alpha,
        "Cl": float(cl),
        "Cd": float(cd),
        "Cm": float(cm),
        "L/D": float(cl / cd if cd > 0 else 0.0),
    }


def predict_point_geometry(surrogate_bundle, t_max, x_t, c_max, x_c, reynolds, alpha, cst=None):
    """Predicts Cl, Cd, Cm for geometric shape parameters or 8-CST coefficients."""
    models = surrogate_bundle["models"]

    if surrogate_bundle.get("model_type") in ("cst_surrogate_v2", "cst_surrogate_v3"):
        from src.train_cst_surrogate import engineer_cst_features
        from src.cst_airfoil import generate_cst_coordinates
        from src.optimize_airfoil import _generate_naca_coordinates, fit_cst_from_coordinates

        if cst is None:
            coords, _, _, _ = _generate_naca_coordinates(t_max, x_t, c_max, x_c)
            cst = fit_cst_from_coordinates(coords)
            if cst is None:
                cst = [-0.15, -0.15, -0.05, 0.02, 0.15, 0.25, 0.20, 0.15]

        cst_mat = np.asarray(cst, dtype=float).reshape(1, 8)
        x_feat = engineer_cst_features(cst_mat, [reynolds], [alpha])
    else:
        x_feat = engineer_features(t_max, x_t, c_max, x_c, reynolds, alpha)

    cl = float(models["cl"].predict(x_feat)[0])
    raw_cd = float(models["cd"].predict(x_feat)[0])
    cd = float(np.exp(raw_cd)) if surrogate_bundle.get("log_cd", False) else raw_cd
    cm = float(models["cm"].predict(x_feat)[0])
    cd = max(cd, 0.0035)

    return {
        "t_max": t_max,
        "x_t": x_t,
        "c_max": c_max,
        "x_c": x_c,
        "cst": cst,
        "reynolds": reynolds,
        "alpha": alpha,
        "Cl": cl,
        "Cd": cd,
        "Cm": cm,
        "L/D": float(cl / cd if cd > 0 else 0.0),
    }


def predict_polar_sweep(model_obj, model_type, airfoil=None, geo=None, reynolds=100000.0, alpha_min=-4.0, alpha_max=14.0, n_points=19):
    """Generates continuous polar sweep."""
    alphas = np.linspace(alpha_min, alpha_max, n_points)
    rows = []

    if model_type in ["mlp", "xgb"]:
        for a in alphas:
            pt = predict_point_designated(model_obj, model_type, airfoil, reynolds, a)
            rows.append(pt)
    else:
        for a in alphas:
            pt = predict_point_geometry(model_obj, geo["t_max"], geo["x_t"], geo["c_max"], geo["x_c"], reynolds, a)
            rows.append(pt)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Predict Airfoil Aerodynamic Coefficients with AI")
    parser.add_argument("--airfoil", type=str, default=None, help="Designated airfoil name (e.g., 'SD7037 (B)')")
    parser.add_argument("--dat", type=str, default=None, help="Path to Selig .dat file to predict")
    parser.add_argument("--geom", action="store_true", help="Direct geometry input mode")
    parser.add_argument("--t_max", type=float, default=0.10, help="Max thickness ratio (t/c)")
    parser.add_argument("--x_t", type=float, default=0.30, help="Chordwise location of max thickness (x/c)")
    parser.add_argument("--c_max", type=float, default=0.03, help="Max camber ratio (c/c)")
    parser.add_argument("--x_c", type=float, default=0.40, help="Chordwise location of max camber (x/c)")
    parser.add_argument("--reynolds", type=float, default=100000.0, help="Reynolds number")
    parser.add_argument("--alpha", type=float, default=4.0, help="Angle of attack in degrees")
    parser.add_argument("--model", type=str, default=None, choices=["mlp", "xgb", "geom"], help="Model type: mlp, xgb, or geom")
    parser.add_argument("--polar", action="store_true", help="Output full aerodynamic polar sweep")

    args = parser.parse_args()

    # Determine mode
    if args.dat:
        geo = extract_shape_parameters(args.dat)
        m_type = "geom"
        model_obj, _ = load_model("geom")
        target_desc = f"File: '{args.dat}' (t/c={geo['t_max']*100:.1f}%, Camber={geo['c_max']*100:.1f}%)"
    elif args.geom or (args.airfoil is None and args.model == "geom"):
        geo = {"t_max": args.t_max, "x_t": args.x_t, "c_max": args.c_max, "x_c": args.x_c}
        m_type = "geom"
        model_obj, _ = load_model("geom")
        target_desc = f"Geometry: t/c={geo['t_max']*100:.1f}%, Camber={geo['c_max']*100:.1f}%"
    else:
        airfoil_name = args.airfoil if args.airfoil else "SD7037 (B)"
        m_type = args.model if args.model in ["mlp", "xgb"] else "mlp"
        model_obj, _ = load_model(m_type)
        target_desc = f"Airfoil: {airfoil_name}"
        geo = None

    if not args.polar:
        if m_type == "geom":
            res = predict_point_geometry(model_obj, geo["t_max"], geo["x_t"], geo["c_max"], geo["x_c"], args.reynolds, args.alpha)
        else:
            res = predict_point_designated(model_obj, m_type, airfoil_name, args.reynolds, args.alpha)

        print("\n" + "=" * 50)
        print(f" AI AERODYNAMIC PREDICTION [{m_type.upper()}]")
        print("=" * 50)
        print(f"Target      : {target_desc}")
        print(f"Reynolds    : {args.reynolds:,.0f}")
        print(f"Alpha       : {args.alpha:+.2f}°")
        print("-" * 50)
        print(f"Lift  (Cl)  : {res['Cl']:+.4f}")
        print(f"Drag  (Cd)  : {res['Cd']:.4f}")
        print(f"Moment(Cm)  : {res['Cm']:+.4f}")
        print(f"L/D Ratio   : {res['L/D']:.2f}")
        print("=" * 50)
    else:
        polar_df = predict_polar_sweep(
            model_obj,
            m_type,
            airfoil=airfoil_name if m_type != "geom" else None,
            geo=geo if m_type == "geom" else None,
            reynolds=args.reynolds,
        )
        print("\n" + "=" * 60)
        print(f" POLAR SWEEP: {target_desc} @ Re={args.reynolds:,.0f}")
        print("=" * 60)
        cols_to_show = ["alpha", "Cl", "Cd", "Cm", "L/D"]
        print(polar_df[cols_to_show].to_string(index=False, justify="right", float_format="%.4f"))
        print("=" * 60)


if __name__ == "__main__":
    main()
