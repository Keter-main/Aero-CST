"""
optimize_airfoil.py
Aerodynamic Inverse Design & Shape Optimization Engine using 8-Parameter
Class-Shape Transformation (CST / Kulfan Parameterization).

Matches the research methodology in:
"Machine Learning Driven Optimisation of Low-Reynolds Number UAV Airfoils
Using Genetic Algorithm" (Udupa et al.)

Geometry Formulation:
  8 CST Bernstein Polynomial Coefficients:
    - CST 1..4: Lower surface shape weights [wl1, wl2, wl3, wl4]
    - CST 5..8: Upper surface shape weights [wu1, wu2, wu3, wu4]
    - zeta(psi) = sqrt(psi) * (1 - psi) * sum(Ai * Bi,3(psi))

Optimizes CST parameters and Angle of Attack to maximize or minimize any aerodynamic objective:
  - max_ld        : Maximum Lift-to-Drag Ratio (Aerodynamic Efficiency)
  - max_cl        : Maximum Lift Coefficient (Heavy Lift, STOL)
  - min_cd        : Minimum Profile Drag (High Speed, Low Power)
  - max_cd        : Maximum Drag (Airbrakes, Spoilers)
  - max_endurance : Loiter/Endurance Factor (Cl^1.5 / Cd)
  - max_range     : Cruise/Range Factor (Cl^0.5 / Cd)
  - min_cm        : Pitch Stability (Quarter-chord pitching moment |Cm| -> 0)
  - target_cl     : Achieving target Cl with minimal drag (maximum L/D at target Cl)
  - Multi-target requirements mode: Arbitrary Cl, Cd, Cm, L/D equality and inequality bounds.

Outputs in 'outputs/<run_name>/':
  1. airfoil.dat             - Exact 2D Selig-format coordinate file for XFLR5 / XFOIL / CFD
  2. airfoil_performance.png - 5-panel high-res aerodynamic polar and shape plot
  3. design_summary.json     - Machine-readable 8-CST coefficients and flight metrics
  4. polar_data.csv          - Complete polar sweep from alpha = -4° to +15°
  5. report.txt              - Formatted engineering summary report with CST parameter table
"""

import os
import sys
import json
import argparse
import datetime
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cst_airfoil import (
    bernstein_basis_3,
    generate_cst_coordinates,
    fit_cst_from_coordinates,
    fit_cst_from_file,
    evaluate_cst_surface,
)
from src.paths import CST_SURROGATE_MODEL, GEOM_SURROGATE_MODEL, OUTPUTS_DIR
from src.train_cst_surrogate import engineer_cst_features


def _extract_mlp_specs(model):
    """Extracts raw weights from a VotingRegressor of StandardScaler+MLPRegressor pipelines."""
    if not hasattr(model, "estimators_"):
        return None
    specs = []
    for est in model.estimators_:
        steps = getattr(est, "named_steps", None)
        if not steps or "standardscaler" not in steps or "mlpregressor" not in steps:
            return None
        scaler = steps["standardscaler"]
        mlp = steps["mlpregressor"]
        specs.append((
            np.asarray(scaler.mean_, dtype=float),
            np.asarray(scaler.scale_, dtype=float),
            [np.asarray(w, dtype=float) for w in mlp.coefs_],
            [np.asarray(b, dtype=float) for b in mlp.intercepts_],
            mlp.activation,
        ))
    return specs


def _fast_mlp_forward(specs, feat_2d):
    """Vectorized NumPy forward pass averaged across bagged MLP estimators."""
    acc = None
    for mean, scale, coefs, intercepts, act in specs:
        z = (feat_2d - mean) / scale
        n_layers = len(coefs)
        for idx in range(n_layers):
            z = z @ coefs[idx] + intercepts[idx]
            if idx < n_layers - 1:
                if act == "tanh":
                    z = np.tanh(z)
                elif act == "relu":
                    z = np.maximum(z, 0.0)
        pred = z.ravel()
        acc = pred if acc is None else (acc + pred)
    return acc / len(specs)


def _get_fast_cache(surrogate_bundle):
    """Caches extracted MLP weights in memory on the surrogate bundle dict."""
    cache = surrogate_bundle.get("_fast_cache")
    if cache is None:
        cache = {}
        for target_name, model in surrogate_bundle["models"].items():
            cache[target_name] = _extract_mlp_specs(model)
        surrogate_bundle["_fast_cache"] = cache
    return cache


def _predict_batch_cst(surrogate_bundle, cst_matrix, reynolds_arr, alpha_arr):
    """Batch prediction of (cl, cd, cm) supporting both CST-v3 (log_cd + MLP) and legacy bundles."""
    feat = engineer_cst_features(cst_matrix, reynolds_arr, alpha_arr)
    models = surrogate_bundle["models"]
    cache = _get_fast_cache(surrogate_bundle)

    out = {}
    for target_name in ("cl", "cd", "cm"):
        specs = cache.get(target_name)
        if specs is not None:
            out[target_name] = _fast_mlp_forward(specs, feat)
        else:
            out[target_name] = np.asarray(models[target_name].predict(feat), dtype=float)

    if surrogate_bundle.get("log_cd", False):
        out["cd"] = np.exp(out["cd"])
    out["cd"] = np.maximum(out["cd"], 0.0035)
    return out["cl"], out["cd"], out["cm"]


def load_surrogate_bundle(bundle_path=None):
    """Loads the trained CST AI surrogate model bundle."""
    candidates = [
        bundle_path,
        str(CST_SURROGATE_MODEL),
        str(GEOM_SURROGATE_MODEL),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return joblib.load(p)
    raise FileNotFoundError(
        "Surrogate model not found. Run 'python src/train_cst_surrogate.py' first."
    )


def predict_aerodynamics_cst(surrogate_bundle, cst_coeffs, reynolds, alpha):
    """
    Evaluates Cl, Cd, Cm, L/D, Endurance, and Range factors for
    an 8-parameter CST airfoil and flight condition.
    """
    cst_matrix = np.asarray(cst_coeffs, dtype=float).reshape(1, 8)
    cl_arr, cd_arr, cm_arr = _predict_batch_cst(surrogate_bundle, cst_matrix, [reynolds], [alpha])
    cl = float(cl_arr[0])
    cd = float(cd_arr[0])
    cm = float(cm_arr[0])

    ld = cl / cd if cd > 0 else 0.0
    endurance = (cl**1.5) / cd if (cl > 0 and cd > 0) else 0.0
    range_factor = (cl**0.5) / cd if (cl > 0 and cd > 0) else 0.0

    return {
        "cl": cl,
        "cd": cd,
        "cm": cm,
        "ld": ld,
        "endurance": endurance,
        "range_factor": range_factor,
    }


def predict_aerodynamics(surrogate_bundle, *args, **kwargs):
    """
    Polymorphic prediction interface:
    Accepts either:
      predict_aerodynamics(surrogate_bundle, cst_coeffs, reynolds, alpha)
      or legacy:
      predict_aerodynamics(surrogate_bundle, t_max, x_t, c_max, x_c, reynolds, alpha)
    """
    if len(args) == 3:
        cst_coeffs, reynolds, alpha = args
        return predict_aerodynamics_cst(surrogate_bundle, cst_coeffs, reynolds, alpha)
    elif len(args) == 6:
        t_max, x_t, c_max, x_c, reynolds, alpha = args
        coords, _, _, _ = _generate_naca_coordinates(t_max, x_t, c_max, x_c)
        cst = fit_cst_from_coordinates(coords)
        if cst is None:
            cst = [-0.15, -0.15, -0.05, 0.02, 0.15, 0.25, 0.20, 0.15]
        return predict_aerodynamics_cst(surrogate_bundle, cst, reynolds, alpha)
    elif "cst_coeffs" in kwargs:
        return predict_aerodynamics_cst(
            surrogate_bundle,
            kwargs["cst_coeffs"],
            kwargs.get("reynolds", 100000.0),
            kwargs.get("alpha", 4.0),
        )
    else:
        raise ValueError("Invalid arguments passed to predict_aerodynamics")


def _generate_naca_coordinates(t_max, x_t, c_max, x_c, n_points=160):
    """Internal helper to convert legacy NACA-type parameters to coordinates."""
    beta = np.linspace(0.0, np.pi, n_points // 2)
    x = 0.5 * (1.0 - np.cos(beta))
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    if c_max > 1e-4 and 0.05 < x_c < 0.95:
        mask_fwd = x <= x_c
        yc[mask_fwd] = (c_max / (x_c**2)) * (2.0 * x_c * x[mask_fwd] - x[mask_fwd]**2)
        dyc_dx[mask_fwd] = (2.0 * c_max / (x_c**2)) * (x_c - x[mask_fwd])

        mask_aft = x > x_c
        yc[mask_aft] = (c_max / ((1.0 - x_c)**2)) * ((1.0 - 2.0 * x_c) + 2.0 * x_c * x[mask_aft] - x[mask_aft]**2)
        dyc_dx[mask_aft] = (2.0 * c_max / ((1.0 - x_c)**2)) * (x_c - x[mask_aft])

    p = np.log(0.30) / np.log(x_t) if (x_t > 0.05 and abs(x_t - 0.30) > 1e-4) else 1.0
    x_warp = np.clip(x**p, 0.0, 1.0)
    yt_raw = 5.0 * 0.10 * (
        0.2969 * np.sqrt(x_warp)
        - 0.1260 * x_warp
        - 0.3516 * (x_warp**2)
        + 0.2843 * (x_warp**3)
        - 0.1036 * (x_warp**4)
    )
    max_raw = np.max(yt_raw)
    yt = (t_max / (2.0 * max_raw)) * yt_raw if max_raw > 0 else np.zeros_like(x)
    yt = np.maximum(yt, 0.0)
    yt[0], yt[-1] = 0.0, 0.0

    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)
    xu[0], yu[0], xl[0], yl[0] = 0.0, 0.0, 0.0, 0.0
    xu[-1], yu[-1], xl[-1], yl[-1] = 1.0, 0.0, 1.0, 0.0

    coords_upper = np.column_stack([xu[::-1], yu[::-1]])
    coords_lower = np.column_stack([xl[1:], yl[1:]])
    return np.vstack([coords_upper, coords_lower]), x, yc, yt * 2.0


def generate_airfoil_coordinates(*args, **kwargs):
    """
    Coordinates generator supporting both CST (list of 8 floats)
    or legacy 4 parameters (t_max, x_t, c_max, x_c).
    """
    if len(args) == 1 and hasattr(args[0], "__len__") and len(args[0]) == 8:
        coords, x, yc, yt, _ = generate_cst_coordinates(args[0], n_points=kwargs.get("n_points", 160))
        return coords, x, yc, yt
    elif len(args) >= 4:
        # Legacy NACA call
        coords, x, yc, yt = _generate_naca_coordinates(args[0], args[1], args[2], args[3], n_points=kwargs.get("n_points", 160))
        return coords, x, yc, yt
    elif "cst_coeffs" in kwargs:
        coords, x, yc, yt, _ = generate_cst_coordinates(kwargs["cst_coeffs"], n_points=kwargs.get("n_points", 160))
        return coords, x, yc, yt
    else:
        raise ValueError("Invalid arguments passed to generate_airfoil_coordinates")


def compute_polar_sweep(surrogate_bundle, cst_coeffs, reynolds, alpha_min=-4.0, alpha_max=15.0, n_points=39):
    """Computes a continuous polar sweep DataFrame for the given CST geometry."""
    if hasattr(cst_coeffs, "__len__") and len(cst_coeffs) == 4:
        coords, _, _, _ = _generate_naca_coordinates(*cst_coeffs)
        cst_coeffs = fit_cst_from_coordinates(coords)

    alphas = np.linspace(alpha_min, alpha_max, n_points)
    cst_matrix = np.tile(np.asarray(cst_coeffs, dtype=float).reshape(1, 8), (n_points, 1))
    re_arr = np.full(n_points, float(reynolds))
    cl_arr, cd_arr, cm_arr = _predict_batch_cst(surrogate_bundle, cst_matrix, re_arr, alphas)

    rows = []
    for i, a in enumerate(alphas):
        cl = float(cl_arr[i])
        cd = float(cd_arr[i])
        cm = float(cm_arr[i])
        ld = cl / cd if cd > 0 else 0.0
        endurance = (cl**1.5) / cd if (cl > 0 and cd > 0) else 0.0
        range_factor = (cl**0.5) / cd if (cl > 0 and cd > 0) else 0.0
        rows.append({
            "alpha": float(round(a, 2)),
            "cl": cl,
            "cd": cd,
            "cm": cm,
            "ld": ld,
            "endurance": endurance,
            "range_factor": range_factor,
        })
    return pd.DataFrame(rows)


def save_selig_dat_file(coords, airfoil_name, filepath="airfoil.dat"):
    """Writes airfoil coordinates to a standard Selig-format .dat file."""
    with open(filepath, "w") as f:
        f.write(f"{airfoil_name}\n")
        for pt in coords:
            f.write(f"  {pt[0]:.6f}   {pt[1]:.6f}\n")


def normalize_target_specs(targets):
    """Normalizes multi-target requirements dictionary."""
    if not targets:
        return {}

    normalized = {}
    valid_metrics = {"cl", "cd", "cm", "ld", "endurance", "range_factor"}

    for k, v in targets.items():
        k_lower = k.lower().strip()
        if k_lower not in valid_metrics:
            continue

        if isinstance(v, (int, float)):
            normalized[k_lower] = {
                "value": float(v),
                "op": "<=" if k_lower == "cd" else "=",
                "weight": 1.0,
            }
        elif isinstance(v, dict):
            val = float(v.get("value", 0.0))
            op = str(v.get("op", "=")).strip()
            if op not in ("=", "==", "<=", "<", ">=", ">"):
                op = "="
            weight = float(v.get("weight", 1.0))
            normalized[k_lower] = {
                "value": val,
                "op": op,
                "weight": max(0.1, weight),
            }

    return normalized


def evaluate_target_compliance(targets, aero):
    """Evaluates target match score and compliance."""
    if not targets:
        return {"items": [], "overall_score": 100.0, "all_satisfied": True}

    metric_names = {
        "cl": "Lift Coefficient (Cl)",
        "cd": "Drag Coefficient (Cd)",
        "cm": "Pitching Moment (Cm)",
        "ld": "Lift-to-Drag Ratio (L/D)",
        "endurance": "Loiter Factor (Cl^1.5/Cd)",
        "range_factor": "Range Factor (Cl^0.5/Cd)",
    }

    scales = {
        "cl": 0.10,
        "cd": 0.002,
        "cm": 0.02,
        "ld": 5.0,
        "endurance": 5.0,
        "range_factor": 5.0,
    }

    items = []
    total_penalty = 0.0
    total_weights = 0.0
    all_satisfied = True

    for metric, spec in targets.items():
        val = aero[metric]
        target_val = spec["value"]
        op = spec["op"]
        w = spec.get("weight", 1.0)
        sc = scales.get(metric, 1.0)
        total_weights += w

        satisfied = False
        delta = val - target_val
        delta_pct = (delta / abs(target_val) * 100.0) if abs(target_val) > 1e-6 else 0.0

        if op in ("=", "=="):
            err_norm = abs(delta) / sc
            satisfied = err_norm <= 0.35
            penalty = min(err_norm, 4.0) * 25.0
        elif op in ("<=", "<"):
            if val <= target_val:
                satisfied = True
                penalty = 0.0
            else:
                err_norm = (val - target_val) / sc
                satisfied = False
                penalty = min(err_norm, 4.0) * 30.0
        elif op in (">=", ">"):
            if val >= target_val:
                satisfied = True
                penalty = 0.0
            else:
                err_norm = (target_val - val) / sc
                satisfied = False
                penalty = min(err_norm, 4.0) * 30.0
        else:
            satisfied = True
            penalty = 0.0

        if not satisfied:
            all_satisfied = False

        total_penalty += w * penalty

        items.append({
            "metric": metric,
            "label": metric_names.get(metric, metric.upper()),
            "achieved": round(val, 4 if metric in ("cl", "cd", "cm") else 2),
            "target": round(target_val, 4 if metric in ("cl", "cd", "cm") else 2),
            "operator": op,
            "satisfied": satisfied,
            "delta": round(delta, 4 if metric in ("cl", "cd", "cm") else 2),
            "delta_pct": round(delta_pct, 2),
            "weight": w,
        })

    avg_penalty = total_penalty / max(total_weights, 1.0)
    overall_score = max(0.0, min(100.0, 100.0 - avg_penalty))

    return {
        "items": items,
        "overall_score": round(overall_score, 1),
        "all_satisfied": all_satisfied,
    }


def optimize_geometry(
    surrogate_bundle,
    objective="max_ld",
    mode="objective",
    targets=None,
    reynolds=100000.0,
    min_thickness=0.07,
    max_thickness=0.18,
    min_camber=0.00,
    max_camber=0.12,
    min_xt=0.15,
    max_xt=0.50,
    min_xc=0.15,
    max_xc=0.65,
    alpha_min=-2.0,
    alpha_max=14.0,
    fixed_alpha=None,
    target_cl=0.8,
    target_cl_min=0.3,
):
    """
    Inverse-designs an airfoil using 8-Parameter CST optimization.
    Design Variables: [CST_1, CST_2, CST_3, CST_4, CST_5, CST_6, CST_7, CST_8, Alpha]
    """
    normalized_targets = normalize_target_specs(targets) if mode == "targets" else {}
    alpha_bounds = (float(fixed_alpha), float(fixed_alpha)) if fixed_alpha is not None else (alpha_min, alpha_max)

    # Use data-driven CST bounds from clean UIUC airfoils when available
    default_cst_bounds = [
        (-0.24, 0.05),  # CST 1 (lower LE weight)
        (-0.28, 0.22),  # CST 2 (lower mid weight)
        (-0.20, 0.14),  # CST 3 (lower aft weight)
        (-0.22, 0.45),  # CST 4 (lower TE weight)
        ( 0.07, 0.32),  # CST 5 (upper LE weight)
        ( 0.08, 0.50),  # CST 6 (upper mid weight)
        ( 0.06, 0.40),  # CST 7 (upper aft weight)
        (-0.04, 0.50),  # CST 8 (upper TE weight)
    ]
    cst_bounds = surrogate_bundle.get("cst_bounds", default_cst_bounds)
    bounds = list(cst_bounds) + [alpha_bounds]

    # Precompute cosine-spaced CST design matrix for ultra-fast surface & curvature checks
    n_chk = 48
    beta_chk = np.linspace(0.0, np.pi, n_chk)
    x_chk = 0.5 * (1.0 - np.cos(beta_chk))
    c_chk = np.sqrt(x_chk) * (1.0 - x_chk)
    b0, b1, b2, b3 = bernstein_basis_3(x_chk)
    M_chk = np.column_stack([c_chk * b0, c_chk * b1, c_chk * b2, c_chk * b3])

    cst_manifold = surrogate_bundle.get("cst_manifold")
    cst_mean = surrogate_bundle.get("cst_mean")
    cst_cov_inv = surrogate_bundle.get("cst_cov_inv")

    scales = {
        "cl": 0.10,
        "cd": 0.002,
        "cm": 0.02,
        "ld": 5.0,
        "endurance": 5.0,
        "range_factor": 5.0,
    }

    has_cl_target = "cl" in normalized_targets
    has_cd_target = "cd" in normalized_targets

    def _count_turns(y_arr, eps=5e-4):
        diffs = np.diff(y_arr)
        # Ignore tiny numerical plateaus so smooth curves aren't miscounted
        sig = np.sign(np.where(np.abs(diffs) > eps, diffs, 0.0))
        nz = sig[sig != 0]
        if len(nz) <= 1:
            return 0
        return int(np.sum(nz[1:] != nz[:-1]))

    def cost_function(p):
        cst = p[:8]
        a = p[8]

        # 1. Fast surface reconstruction
        yl = M_chk @ cst[0:4]
        yu = M_chk @ cst[4:8]
        yt = yu - yl
        yc = 0.5 * (yu + yl)

        # Positive interior thickness (no self-intersection; real sharp-TE airfoils taper near x=0 and x=1)
        min_yt_all = float(np.min(yt[1:-1]))
        min_yt_mid = float(np.min(yt[8:-8]))
        if min_yt_all <= 1e-5:
            return 1000.0 + (1e-4 - min_yt_all) * 10000.0
        if min_yt_mid <= 0.004:
            return 900.0 + (0.004 - min_yt_mid) * 5000.0

        t_max = float(np.max(yt))
        c_max = float(np.max(yc))

        # 2. Geometric envelope constraints (thickness & camber)
        geo_penalty = 0.0
        if t_max < min_thickness:
            geo_penalty += 400.0 * ((min_thickness - t_max) / 0.01) ** 2
        elif t_max > max_thickness:
            geo_penalty += 400.0 * ((t_max - max_thickness) / 0.01) ** 2

        if c_max < min_camber:
            geo_penalty += 250.0 * ((min_camber - c_max) / 0.01) ** 2
        elif c_max > max_camber:
            geo_penalty += 250.0 * ((c_max - max_camber) / 0.01) ** 2

        # 3. Airfoil smoothness / anti-waviness checks
        u_turns = _count_turns(yu)
        l_turns = _count_turns(yl)
        if u_turns > 1:
            geo_penalty += 350.0 * (u_turns - 1)
        if l_turns > 2:
            geo_penalty += 350.0 * (l_turns - 2)

        # Penalize oscillating CST Bernstein weights (2nd differences)
        d2_l = float(np.max(np.abs(cst[2:4] - 2.0 * cst[1:3] + cst[0:2])))
        d2_u = float(np.max(np.abs(cst[6:8] - 2.0 * cst[5:7] + cst[4:6])))
        if d2_l > 0.42:
            geo_penalty += 150.0 * ((d2_l - 0.42) / 0.1) ** 2
        if d2_u > 0.42:
            geo_penalty += 150.0 * ((d2_u - 0.42) / 0.1) ** 2

        # 4. In-distribution airfoil manifold regularization (prevents non-airfoil extrapolation)
        if cst_manifold is not None and cst_mean is not None and cst_cov_inv is not None:
            diff = cst - cst_mean
            mahal = float(np.sqrt(max(0.0, diff @ cst_cov_inv @ diff)))
            dists = np.linalg.norm(cst_manifold - cst, axis=1)
            nn_dist = float(np.min(dists))
            if mahal > 3.5:
                geo_penalty += 80.0 * ((mahal - 3.5) ** 2)
            if nn_dist > 0.14:
                geo_penalty += 250.0 * (((nn_dist - 0.14) / 0.05) ** 2)
            # Mild tie-breaker keeping shapes well-supported by training manifold
            geo_penalty += 0.25 * max(0.0, mahal - 1.5) ** 2

        if geo_penalty > 400.0:
            return 600.0 + geo_penalty

        # 5. Aerodynamic evaluation via smooth CST surrogate model
        aero = predict_aerodynamics_cst(surrogate_bundle, cst, reynolds, a)
        cl = aero["cl"]
        cd = aero["cd"]
        cm = aero["cm"]
        ld = aero["ld"]
        endurance = aero["endurance"]
        range_factor = aero["range_factor"]

        # === Mode 1: Multi-Target Requirements Matching ===
        if mode == "targets":
            total_loss = geo_penalty
            for k, spec in normalized_targets.items():
                val = aero[k]
                tval = spec["value"]
                op = spec["op"]
                w = spec.get("weight", 1.0)
                sc = scales.get(k, 1.0)
                err = (val - tval) / sc

                if op in ("=", "=="):
                    total_loss += w * 100.0 * (err ** 2)
                elif op in ("<=", "<"):
                    if val > tval:
                        total_loss += w * 200.0 * (err ** 2)
                    else:
                        total_loss += -0.1 * ((tval - val) / sc)
                elif op in (">=", ">"):
                    if val < tval:
                        total_loss += w * 200.0 * (err ** 2)
                    else:
                        total_loss += -0.1 * ((val - tval) / sc)

            if has_cl_target and not has_cd_target:
                total_loss += 5.0 * (cd / scales["cd"])
            elif has_cd_target and not has_cl_target:
                total_loss -= 5.0 * (cl / scales["cl"])

            return total_loss

        # === Mode 2: Direct Objective Optimization ===
        if objective == "max_cl":
            return -cl + geo_penalty

        elif objective == "max_ld":
            if cl < 0.15:
                return 100.0 - cl + geo_penalty
            return -ld + geo_penalty

        elif objective == "min_cd":
            lift_penalty = max(0.0, target_cl_min - cl) * 50.0
            return cd * 1000.0 + lift_penalty + geo_penalty

        elif objective == "max_cd":
            return -cd * 1000.0 + geo_penalty

        elif objective == "max_endurance":
            if cl < 0.15:
                return 200.0 - cl + geo_penalty
            return -endurance + geo_penalty

        elif objective == "max_range":
            if cl < 0.15:
                return 200.0 - cl + geo_penalty
            return -range_factor + geo_penalty

        elif objective == "min_cm":
            lift_penalty = max(0.0, 0.25 - cl) * 20.0
            return abs(cm) * 100.0 + cd * 50.0 + lift_penalty + geo_penalty

        elif objective == "target_cl":
            cl_penalty = 80.0 * ((cl - target_cl) ** 2)
            return cd * 1000.0 + cl_penalty + geo_penalty

        return -ld + geo_penalty

    # Build a smart seeded initial population from real UIUC CST airfoils inside/near the structural envelope
    rng = np.random.default_rng(42)
    b_low = np.array([b[0] for b in bounds], dtype=float)
    b_high = np.array([b[1] for b in bounds], dtype=float)

    if cst_manifold is not None and len(cst_manifold) > 0:
        t_arr = surrogate_bundle.get("cst_t_max")
        c_arr = surrogate_bundle.get("cst_c_max")
        if t_arr is not None and c_arr is not None:
            valid_mask = (
                (t_arr >= min_thickness - 0.01) & (t_arr <= max_thickness + 0.01)
                & (c_arr >= min_camber - 0.01) & (c_arr <= max_camber + 0.01)
            )
            seeds = cst_manifold[valid_mask] if np.sum(valid_mask) >= 5 else cst_manifold
        else:
            seeds = cst_manifold

        # Quickly screen each valid seed airfoil across candidate alphas to find optimal starting attitudes
        a_lo, a_hi = alpha_bounds
        alpha_grid = np.array([a_lo]) if a_lo == a_hi else np.linspace(max(a_lo, -1.0), min(a_hi, 14.0), 16)
        best_seed_rows = []
        for s_cst in seeds:
            best_row = None
            best_val = float("inf")
            for a_cand in alpha_grid:
                cand = np.clip(np.append(s_cst, a_cand), b_low, b_high)
                val = cost_function(cand)
                if val < best_val:
                    best_val = val
                    best_row = cand
            best_seed_rows.append((best_val, best_row))
        best_seed_rows.sort(key=lambda x: x[0])

        pop_size = 90
        init_rows = [row for _, row in best_seed_rows[: min(len(best_seed_rows), pop_size // 2)]]
        top_seeds = [row for _, row in best_seed_rows[: max(5, min(15, len(best_seed_rows)))]]

        while len(init_rows) < pop_size:
            if len(init_rows) < (pop_size * 3) // 4:
                # Convex blend of two top-performing real airfoils
                r1 = top_seeds[int(rng.integers(0, len(top_seeds)))]
                r2 = top_seeds[int(rng.integers(0, len(top_seeds)))]
                w = rng.uniform(0.15, 0.85)
                row = w * r1 + (1.0 - w) * r2
            else:
                # Smooth perturbation around a top-performing real airfoil
                base = top_seeds[int(rng.integers(0, len(top_seeds)))].copy()
                base[:8] += rng.normal(0.0, 0.02, size=8)
                if a_lo < a_hi:
                    base[8] += rng.normal(0.0, 0.8)
                row = base
            init_rows.append(np.clip(row, b_low, b_high))
        init_arg = np.array(init_rows, dtype=float)
    else:
        init_arg = "latinhypercube"

    # Global Differential Evolution on 8 CST parameters + Alpha
    result = differential_evolution(
        cost_function,
        bounds,
        init=init_arg,
        strategy="best1bin",
        maxiter=70,
        popsize=10,
        tol=1e-6,
        atol=1e-6,
        mutation=(0.5, 1.0),
        recombination=0.8,
        polish=False,
        seed=42,
    )

    opt_p = result.x
    best_cost = result.fun

    # Smooth Gradient Local Refinement (multi-start from DE winner + top screened seed)
    candidates = [opt_p]
    if isinstance(init_arg, np.ndarray) and len(init_arg) > 0:
        candidates.append(init_arg[0])
    for cand_p in candidates:
        try:
            refine = minimize(
                cost_function,
                cand_p,
                bounds=bounds,
                method="L-BFGS-B",
                options={"maxiter": 70, "ftol": 1e-8},
            )
            if refine.fun < best_cost:
                best_cost = refine.fun
                opt_p = refine.x
        except Exception:
            pass

    cst_opt = opt_p[:8].tolist()
    a_opt = float(opt_p[8])

    coords, x_grid, yc, yt, geo_metrics = generate_cst_coordinates(cst_opt, n_points=160)
    aero_opt = predict_aerodynamics_cst(surrogate_bundle, cst_opt, reynolds, a_opt)

    compliance = evaluate_target_compliance(normalized_targets, aero_opt) if mode == "targets" else None

    return {
        "mode": mode,
        "targets": normalized_targets if mode == "targets" else {},
        "compliance": compliance,
        "cst_coefficients": [round(float(c), 5) for c in cst_opt],
        "cst_lower": [round(float(c), 5) for c in cst_opt[0:4]],
        "cst_upper": [round(float(c), 5) for c in cst_opt[4:8]],
        "t_max": float(geo_metrics["t_max"]),
        "x_t": float(geo_metrics["x_t"]),
        "c_max": float(geo_metrics["c_max"]),
        "x_c": float(geo_metrics["x_c"]),
        "r_le": float(geo_metrics["r_le"]),
        "alpha": float(a_opt),
        "Cl": float(aero_opt["cl"]),
        "Cd": float(aero_opt["cd"]),
        "Cm": float(aero_opt["cm"]),
        "L/D": float(aero_opt["ld"]),
        "endurance": float(aero_opt["endurance"]),
        "range_factor": float(aero_opt["range_factor"]),
        "reynolds": float(reynolds),
        "objective": objective if mode != "targets" else "multi_target_inverse",
    }


def plot_optimization_results(opt_res, surrogate_bundle, polar_df, save_path="airfoil_performance.png"):
    """
    Generates a professional 5-panel analytical visualization:
      1. Airfoil Cross-Section Geometry (with 8 CST Bernstein coefficients)
      2. Lift Polar (Cl vs Alpha)
      3. Drag Polar (Cd vs Alpha)
      4. Aerodynamic Efficiency (L/D vs Alpha)
      5. Lilienthal Drag Polar (Cl vs Cd)
    """
    cst_coeffs = opt_res.get("cst_coefficients")
    coords, x_chord, yc, _, _ = generate_cst_coordinates(cst_coeffs, n_points=160)

    alphas = polar_df["alpha"].values
    cls = polar_df["cl"].values
    cds = polar_df["cd"].values
    lds = polar_df["ld"].values

    targets = opt_res.get("targets", {})
    mode = opt_res.get("mode", "objective")

    fig = plt.figure(figsize=(15, 9), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.28)

    title_mode = "Target Requirements Spec" if mode == "targets" else opt_res['objective'].upper()

    # 1. Airfoil Cross-Section Geometry
    ax_geo = fig.add_subplot(gs[0, :])
    ax_geo.plot(coords[:, 0], coords[:, 1], "navy", lw=2.5, label="Optimized CST Airfoil Surface")
    ax_geo.plot(x_chord, yc, "crimson", ls="--", lw=1.8, label=f"Mean Camber Line ({opt_res['c_max']*100:.1f}%)")
    ax_geo.fill(coords[:, 0], coords[:, 1], color="deepskyblue", alpha=0.25)
    ax_geo.axvline(opt_res["x_t"], color="gray", ls=":", alpha=0.7)

    cst_str_lower = f"Lower CST: [{', '.join(f'{w:+.3f}' for w in opt_res['cst_lower'])}]"
    cst_str_upper = f"Upper CST: [{', '.join(f'{w:+.3f}' for w in opt_res['cst_upper'])}]"

    ax_geo.text(
        0.012,
        0.95,
        f"CST Parameterization (Order 3 Bernstein):\n{cst_str_upper}\n{cst_str_lower}",
        transform=ax_geo.transAxes,
        va="top",
        fontsize=8.5,
        color="darkslategray",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="teal", alpha=0.92),
    )
    ax_geo.text(
        opt_res["x_t"] + 0.02,
        -opt_res["t_max"] * 0.7,
        f" Max t/c: {opt_res['t_max']*100:.1f}%\n @ {opt_res['x_t']*100:.1f}% c",
        fontsize=9,
        color="darkblue",
    )
    ax_geo.set_aspect("equal", adjustable="datalim")
    ax_geo.set_xlim(-0.02, 1.02)
    ax_geo.set_xlabel("Chordwise Position ($x / c$)", fontsize=11, fontweight="bold")
    ax_geo.set_ylabel("Thickness / Camber ($y / c$)", fontsize=11, fontweight="bold")
    ax_geo.set_title(
        f"CST-8 Airfoil Geometry [{title_mode}] | "
        f"t/c = {opt_res['t_max']*100:.2f}% @ {opt_res['x_t']*100:.1f}% c  |  "
        f"Camber = {opt_res['c_max']*100:.2f}% @ {opt_res['x_c']*100:.1f}% c",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax_geo.grid(True, alpha=0.3, linestyle="--")
    ax_geo.legend(loc="upper right", frameon=True)

    # 2. Lift Curve
    ax_cl = fig.add_subplot(gs[1, 0])
    ax_cl.plot(alphas, cls, color="firebrick", lw=2.2, label="AI Polar")
    ax_cl.scatter([opt_res["alpha"]], [opt_res["Cl"]], color="black", s=90, zorder=6, label=f"Design Cl={opt_res['Cl']:.3f}")
    if "cl" in targets:
        tcl = targets["cl"]["value"]
        top = targets["cl"]["op"]
        ax_cl.axhline(tcl, color="darkorange", ls="--", lw=1.8, label=f"Target: {top} {tcl:.2f}")
    ax_cl.set_xlabel(r"Angle of Attack $\alpha$ (deg)", fontsize=10)
    ax_cl.set_ylabel(r"Lift Coefficient $C_l$", fontsize=10)
    ax_cl.set_title(r"Lift Curve ($C_l$ vs $\alpha$)", fontsize=11, fontweight="bold")
    ax_cl.grid(True, alpha=0.3)
    ax_cl.legend(loc="upper left", fontsize=8.0)

    # 3. Drag Curve
    ax_cd = fig.add_subplot(gs[1, 1])
    ax_cd.plot(alphas, cds, color="royalblue", lw=2.2, label="AI Polar")
    ax_cd.scatter([opt_res["alpha"]], [opt_res["Cd"]], color="black", s=90, zorder=6, label=f"Design Cd={opt_res['Cd']:.4f}")
    if "cd" in targets:
        tcd = targets["cd"]["value"]
        top = targets["cd"]["op"]
        ax_cd.axhline(tcd, color="darkorange", ls="--", lw=1.8, label=f"Target: {top} {tcd:.4f}")
    ax_cd.set_xlabel(r"Angle of Attack $\alpha$ (deg)", fontsize=10)
    ax_cd.set_ylabel(r"Drag Coefficient $C_d$", fontsize=10)
    ax_cd.set_title(r"Drag Curve ($C_d$ vs $\alpha$)", fontsize=11, fontweight="bold")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(loc="upper left", fontsize=8.0)

    # 4. Aerodynamic Efficiency
    ax_ld = fig.add_subplot(gs[1, 2])
    ax_ld.plot(alphas, lds, color="forestgreen", lw=2.2, label="AI Polar")
    ax_ld.scatter([opt_res["alpha"]], [opt_res["L/D"]], color="black", s=90, zorder=6, label=f"Design L/D={opt_res['L/D']:.1f}")
    if "ld" in targets:
        tld = targets["ld"]["value"]
        top = targets["ld"]["op"]
        ax_ld.axhline(tld, color="darkorange", ls="--", lw=1.8, label=f"Target: {top} {tld:.1f}")
    ax_ld.set_xlabel(r"Angle of Attack $\alpha$ (deg)", fontsize=10)
    ax_ld.set_ylabel(r"Lift-to-Drag Ratio $L/D$", fontsize=10)
    ax_ld.set_title(r"Efficiency ($L/D$ vs $\alpha$)", fontsize=11, fontweight="bold")
    ax_ld.grid(True, alpha=0.3)
    ax_ld.legend(loc="upper left", fontsize=8.0)

    # 5. Lilienthal Drag Polar
    ax_polar = fig.add_subplot(gs[1, 3])
    ax_polar.plot(cds, cls, color="darkviolet", lw=2.2, label="Drag Polar")
    ax_polar.scatter([opt_res["Cd"]], [opt_res["Cl"]], color="black", s=90, zorder=6, label="Design Point")
    if "cl" in targets and "cd" in targets:
        ax_polar.scatter(
            [targets["cd"]["value"]],
            [targets["cl"]["value"]],
            color="darkorange",
            marker="*",
            s=160,
            zorder=7,
            label="Target Goal",
        )
    ax_polar.set_xlabel(r"Drag Coefficient $C_d$", fontsize=10)
    ax_polar.set_ylabel(r"Lift Coefficient $C_l$", fontsize=10)
    ax_polar.set_title(r"Drag Polar ($C_l$ vs $C_d$)", fontsize=11, fontweight="bold")
    ax_polar.grid(True, alpha=0.3)
    ax_polar.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_structured_run_outputs(opt_res, surrogate_bundle, run_dir=None, design_name=None):
    """
    Saves complete artifacts for an optimization run:
      1. airfoil.dat
      2. airfoil_performance.png
      3. design_summary.json (including 8 CST coefficients)
      4. polar_data.csv
      5. report.txt
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = opt_res.get("mode", "objective")
    targets = opt_res.get("targets", {})
    compliance = opt_res.get("compliance")

    if run_dir is None:
        name_tag = (
            design_name.replace(" ", "_")
            if design_name
            else (f"TargetSpec_{timestamp}" if mode == "targets" else f"{opt_res['objective'].upper()}_{timestamp}")
        )
        run_name = f"run_{timestamp}_{name_tag}"
        run_dir = os.path.join(OUTPUTS_DIR, run_name)

    os.makedirs(run_dir, exist_ok=True)

    cst_coeffs = opt_res["cst_coefficients"]
    coords, _, _, _, _ = generate_cst_coordinates(cst_coeffs, n_points=160)

    # 1. Selig .dat coordinate file
    dat_path = os.path.join(run_dir, "airfoil.dat")
    airfoil_label = f"AI-CST-Airfoil [{design_name or (name_tag.upper())}] (Re={opt_res['reynolds']:,.0f})"
    save_selig_dat_file(coords, airfoil_label, filepath=dat_path)

    # 2. Polar sweep data CSV
    polar_df = compute_polar_sweep(
        surrogate_bundle,
        cst_coeffs,
        opt_res["reynolds"],
    )
    csv_path = os.path.join(run_dir, "polar_data.csv")
    polar_df.to_csv(csv_path, index=False)

    # 3. 5-panel analytical plot PNG
    plot_path = os.path.join(run_dir, "airfoil_performance.png")
    plot_optimization_results(opt_res, surrogate_bundle, polar_df, save_path=plot_path)

    # 4. JSON Summary
    summary_data = {
        "design_name": design_name or (f"Airfoil_TargetSpec" if mode == "targets" else f"Airfoil_{opt_res['objective'].upper()}"),
        "timestamp": timestamp,
        "mode": mode,
        "objective": opt_res["objective"],
        "targets": targets,
        "compliance": compliance,
        "reynolds": opt_res["reynolds"],
        "cst_parameterization": {
            "method": "Class-Shape Transformation (CST)",
            "order": 3,
            "cst_1_lower_0": opt_res["cst_coefficients"][0],
            "cst_2_lower_1": opt_res["cst_coefficients"][1],
            "cst_3_lower_2": opt_res["cst_coefficients"][2],
            "cst_4_lower_3": opt_res["cst_coefficients"][3],
            "cst_5_upper_0": opt_res["cst_coefficients"][4],
            "cst_6_upper_1": opt_res["cst_coefficients"][5],
            "cst_7_upper_2": opt_res["cst_coefficients"][6],
            "cst_8_upper_3": opt_res["cst_coefficients"][7],
            "cst_all": opt_res["cst_coefficients"],
        },
        "geometry": {
            "max_thickness_ratio": opt_res["t_max"],
            "max_thickness_percent": round(opt_res["t_max"] * 100, 2),
            "thickness_loc_chord_ratio": opt_res["x_t"],
            "thickness_loc_chord_percent": round(opt_res["x_t"] * 100, 1),
            "max_camber_ratio": opt_res["c_max"],
            "max_camber_percent": round(opt_res["c_max"] * 100, 2),
            "camber_loc_chord_ratio": opt_res["x_c"],
            "camber_loc_chord_percent": round(opt_res["x_c"] * 100, 1),
        },
        "performance": {
            "optimal_alpha_deg": round(opt_res["alpha"], 2),
            "lift_cl": round(opt_res["Cl"], 4),
            "drag_cd": round(opt_res["Cd"], 4),
            "moment_cm": round(opt_res["Cm"], 4),
            "efficiency_ld": round(opt_res["L/D"], 2),
            "loiter_endurance_factor": round(opt_res["endurance"], 2),
            "range_cruise_factor": round(opt_res["range_factor"], 2),
        },
        "files": {
            "dat_file": "airfoil.dat",
            "plot_file": "airfoil_performance.png",
            "polar_csv": "polar_data.csv",
            "report_txt": "report.txt",
        },
    }
    json_path = os.path.join(run_dir, "design_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    # 5. Formatted Report TXT
    cst_sec = f"""----------------------------------------------------------
8-PARAMETER CST GEOMETRY WEIGHTS (Class-Shape Transformation):
  Lower Surface (CST 1..4): [{', '.join(f'{w:+.4f}' for w in opt_res['cst_lower'])}]
  Upper Surface (CST 5..8): [{', '.join(f'{w:+.4f}' for w in opt_res['cst_upper'])}]
  Formula: zeta(psi) = sqrt(psi) * (1 - psi) * sum(A_i * B_{{i,3}}(psi))
"""
    target_section = ""
    if mode == "targets" and compliance:
        target_section = f"""----------------------------------------------------------
TARGET REQUIREMENT COMPLIANCE & VERIFICATION:
Overall Spec Match Score : {compliance['overall_score']:.1f}% ({'ALL SATISFIED' if compliance['all_satisfied'] else 'PARTIAL / FEASIBLE'})
"""
        for it in compliance.get("items", []):
            status_tag = "MATCHED" if it["satisfied"] else "BEST EFFORT"
            target_section += (
                f"  * {it['label']:<26}: Target {it['operator']} {it['target']:<7} | "
                f"Achieved: {it['achieved']:<7} ({it['delta_pct']:+6.2f}%) [{status_tag}]\n"
            )

    report_text = f"""==========================================================
AERO-AI CST INVERSE AIRFOIL SYNTHESIS REPORT
==========================================================
Timestamp            : {timestamp}
Design Profile Name  : {summary_data['design_name']}
Optimization Mode    : {mode.upper()} ({opt_res['objective']})
Operating Reynolds   : {opt_res['reynolds']:,.0f}
Design Alpha         : {opt_res['alpha']:.2f} deg

{cst_sec}
----------------------------------------------------------
DERIVED PHYSICAL SHAPE METRICS:
  Max Thickness (t/c): {opt_res['t_max']*100:.2f}% (at {opt_res['x_t']*100:.1f}% chord)
  Max Camber (c/c)   : {opt_res['c_max']*100:.2f}% (at {opt_res['x_c']*100:.1f}% chord)

----------------------------------------------------------
AERODYNAMIC PERFORMANCE AT DESIGN POINT:
  Lift Coefficient (Cl)         : {opt_res['Cl']:.4f}
  Drag Coefficient (Cd)         : {opt_res['Cd']:.4f}
  Quarter-Chord Moment (Cm)     : {opt_res['Cm']:.4f}
  Aerodynamic Efficiency (L/D)  : {opt_res['L/D']:.2f}
  Loiter Factor (Cl^1.5 / Cd)   : {opt_res['endurance']:.2f}
  Range Factor (Cl^0.5 / Cd)    : {opt_res['range_factor']:.2f}

{target_section}
----------------------------------------------------------
OUTPUT ARTIFACTS GENERATED:
  * Selig Coordinates : {os.path.abspath(dat_path)}
  * Analytical Plot   : {os.path.abspath(plot_path)}
  * Polar Sweep CSV   : {os.path.abspath(csv_path)}
  * JSON Summary      : {os.path.abspath(json_path)}
==========================================================
"""
    report_path = os.path.join(run_dir, "report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    return {
        "run_dir": run_dir,
        "dat_path": dat_path,
        "plot_path": plot_path,
        "csv_path": csv_path,
        "json_path": json_path,
        "report_path": report_path,
        "summary": summary_data,
        "report_text": report_text,
    }


def main():
    parser = argparse.ArgumentParser(description="Aero-AI CST Airfoil Optimizer")
    parser.add_argument("--mode", type=str, default="objective", choices=["objective", "targets"])
    parser.add_argument("--objective", type=str, default="max_ld")
    parser.add_argument("--target_cl", type=float, default=None)
    parser.add_argument("--target_cd", type=float, default=None)
    parser.add_argument("--target_ld", type=float, default=None)
    parser.add_argument("--target_cm", type=float, default=None)
    parser.add_argument("--reynolds", type=float, default=100000.0)
    parser.add_argument("--min_thickness", type=float, default=0.07)
    parser.add_argument("--max_thickness", type=float, default=0.18)
    parser.add_argument("--min_camber", type=float, default=0.00)
    parser.add_argument("--max_camber", type=float, default=0.12)
    parser.add_argument("--alpha_min", type=float, default=-2.0)
    parser.add_argument("--alpha_max", type=float, default=14.0)
    parser.add_argument("--fixed_alpha", type=float, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--outdir", type=str, default=None)

    args = parser.parse_args()

    targets = {}
    if args.target_cl is not None:
        targets["cl"] = {"value": args.target_cl, "op": "=", "weight": 1.0}
    if args.target_cd is not None:
        targets["cd"] = {"value": args.target_cd, "op": "<=", "weight": 1.0}
    if args.target_ld is not None:
        targets["ld"] = {"value": args.target_ld, "op": ">=", "weight": 1.0}
    if args.target_cm is not None:
        targets["cm"] = {"value": args.target_cm, "op": "=", "weight": 1.0}

    mode = "targets" if targets else args.mode

    bundle = load_surrogate_bundle()

    print(f"\nRunning AI Aerodynamic Optimization with 8-Parameter CST in [{mode.upper()}] mode...")
    res = optimize_geometry(
        bundle,
        objective=args.objective,
        mode=mode,
        targets=targets,
        reynolds=args.reynolds,
        min_thickness=args.min_thickness,
        max_thickness=args.max_thickness,
        min_camber=args.min_camber,
        max_camber=args.max_camber,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        fixed_alpha=args.fixed_alpha,
    )

    outputs = save_structured_run_outputs(
        res,
        bundle,
        run_dir=args.outdir,
        design_name=args.name,
    )

    print(outputs["report_text"])


if __name__ == "__main__":
    main()
