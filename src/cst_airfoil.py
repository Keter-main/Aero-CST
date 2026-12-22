"""
cst_airfoil.py
Class-Shape Transformation (CST / Kulfan) parameterization engine for 2D airfoils.

Matches the formulation in:
"Machine Learning Driven Optimisation of Low-Reynolds Number UAV Airfoils
Using Genetic Algorithm" (Udupa et al.)

Formulation:
  zeta(psi) = C(psi) * S(psi) + psi * delta_z_te
  where:
    psi = x / c
    C(psi) = sqrt(psi) * (1 - psi)  [Class function for subsonic airfoil with round nose & sharp TE]
    S(psi) = sum_{i=0}^N A_i * B_{i, N}(psi)  [Shape function using Bernstein polynomials]

For 3rd-order Bernstein polynomials (N=3, 4 weights per surface):
  B_{0, 3}(psi) = (1 - psi)^3
  B_{1, 3}(psi) = 3 * psi * (1 - psi)^2
  B_{2, 3}(psi) = 3 * psi^2 * (1 - psi)
  B_{3, 3}(psi) = psi^3

Total 8 CST parameters:
  - CST_1 to CST_4: Lower surface shape weights [A_{l, 0}, A_{l, 1}, A_{l, 2}, A_{l, 3}]
  - CST_5 to CST_8: Upper surface shape weights [A_{u, 0}, A_{u, 1}, A_{u, 2}, A_{u, 3}]
"""

import os
import numpy as np
from scipy.interpolate import interp1d


def bernstein_basis_3(x):
    """
    Evaluates 3rd-order Bernstein basis polynomials at chordwise points x in [0, 1].
    Returns (B0, B1, B2, B3) each of shape matching x.
    """
    x = np.asarray(x, dtype=float)
    omx = 1.0 - x
    b0 = omx**3
    b1 = 3.0 * x * (omx**2)
    b2 = 3.0 * (x**2) * omx
    b3 = x**3
    return b0, b1, b2, b3


def evaluate_cst_surface(x, weights, dz_te=0.0):
    """
    Evaluates y(x) for a surface given 4 CST weights: [A0, A1, A2, A3].
    y(x) = sqrt(x) * (1 - x) * sum(A_i * B_{i, 3}(x)) + x * dz_te
    """
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    c_func = np.sqrt(x) * (1.0 - x)
    b0, b1, b2, b3 = bernstein_basis_3(x)
    shape_func = (
        weights[0] * b0
        + weights[1] * b1
        + weights[2] * b2
        + weights[3] * b3
    )
    return c_func * shape_func + x * dz_te


def generate_cst_coordinates(cst_coeffs, n_points=160, dz_te=0.0):
    """
    Synthesizes complete 2D Selig-format coordinates from 8 CST coefficients.
    
    Parameters:
      cst_coeffs : list or array-like of 8 floats:
                   [cst1, cst2, cst3, cst4, cst5, cst6, cst7, cst8]
                   cst1..cst4: Lower surface weights
                   cst5..cst8: Upper surface weights
      n_points   : Total number of loop coordinates (default 160)
      dz_te      : Trailing edge thickness offset (default 0.0)
      
    Returns:
      coords     : (n_points, 2) array of [x, y] in Selig loop order (TE upper -> LE -> TE lower)
      x_grid     : Cosine-clustered chordwise stations from 0 to 1
      yc         : Mean camber line coordinates y_c(x)
      yt         : Thickness distribution y_t(x) = y_u(x) - y_l(x)
      metrics    : Dictionary of derived aerodynamic metrics (t_max, x_t, c_max, x_c, etc.)
    """
    cst = np.asarray(cst_coeffs, dtype=float)
    if len(cst) != 8:
        raise ValueError(f"Expected 8 CST coefficients, got {len(cst)}")

    lower_weights = cst[0:4]
    upper_weights = cst[4:8]

    # Cosine spacing clustering points at leading and trailing edges
    n_half = n_points // 2
    beta = np.linspace(0.0, np.pi, n_half)
    x_grid = 0.5 * (1.0 - np.cos(beta))
    x_grid[0] = 0.0
    x_grid[-1] = 1.0

    yu = evaluate_cst_surface(x_grid, upper_weights, dz_te=dz_te / 2.0)
    yl = evaluate_cst_surface(x_grid, lower_weights, dz_te=-dz_te / 2.0)

    # Force exact leading edge (0, 0) and trailing edge
    yu[0] = 0.0
    yl[0] = 0.0

    # Upper surface: from TE (x=1) down to LE (x=0)
    coords_upper = np.column_stack([x_grid[::-1], yu[::-1]])
    # Lower surface: from LE (x=0, skip first) to TE (x=1)
    coords_lower = np.column_stack([x_grid[1:], yl[1:]])
    coords = np.vstack([coords_upper, coords_lower])

    yc = (yu + yl) / 2.0
    yt = yu - yl

    # Derived geometric metrics
    t_max = float(np.max(yt))
    x_t = float(x_grid[np.argmax(yt)])
    c_max = float(np.max(yc))
    x_c = float(x_grid[np.argmax(yc)])

    # Approximate leading edge radius r_le = 0.5 * A0^2
    r_le_upper = 0.5 * (upper_weights[0]**2) if upper_weights[0] > 0 else 0.0
    r_le_lower = 0.5 * (lower_weights[0]**2) if lower_weights[0] < 0 else 0.0
    r_le = (r_le_upper + r_le_lower) / 2.0

    metrics = {
        "t_max": t_max,
        "x_t": x_t,
        "c_max": c_max,
        "x_c": x_c,
        "r_le": r_le,
        "cst_lower": [float(w) for w in lower_weights],
        "cst_upper": [float(w) for w in upper_weights],
        "cst_all": [float(c) for c in cst],
    }

    return coords, x_grid, yc, yt, metrics


def fit_cst_from_coordinates(coords, n_sample=120):
    """
    Fits 8 CST coefficients to arbitrary 2D airfoil surface coordinates.
    coords: (N, 2) array of [x, y] in Selig order.
    Returns: cst_coeffs (8 floats) [CST_1..CST_8] or None on failure.
    """
    try:
        coords = np.asarray(coords, dtype=float)
        if len(coords) < 10:
            return None

        # Normalize chord if needed
        x_min, x_max = np.min(coords[:, 0]), np.max(coords[:, 0])
        chord = x_max - x_min
        if chord <= 0:
            return None
        coords[:, 0] = (coords[:, 0] - x_min) / chord

        # Separate into upper and lower surfaces
        le_idx = int(np.argmin(coords[:, 0]))
        upper = coords[: le_idx + 1]
        lower = coords[le_idx:]

        upper = upper[np.argsort(upper[:, 0])]
        lower = lower[np.argsort(lower[:, 0])]

        # Interpolate onto a dense chordwise grid avoiding singularities at 0 and 1
        x_eval = np.linspace(0.002, 0.998, n_sample)
        fu = interp1d(upper[:, 0], upper[:, 1], kind="cubic", fill_value="extrapolate")
        fl = interp1d(lower[:, 0], lower[:, 1], kind="cubic", fill_value="extrapolate")
        yu = fu(x_eval)
        yl = fl(x_eval)

        # Build least-squares design matrix: X_mat * A = y
        c_func = np.sqrt(x_eval) * (1.0 - x_eval)
        b0, b1, b2, b3 = bernstein_basis_3(x_eval)
        x_mat = np.column_stack([
            c_func * b0,
            c_func * b1,
            c_func * b2,
            c_func * b3,
        ])

        au, _, _, _ = np.linalg.lstsq(x_mat, yu, rcond=None)
        al, _, _, _ = np.linalg.lstsq(x_mat, yl, rcond=None)

        cst = [
            float(al[0]), float(al[1]), float(al[2]), float(al[3]),
            float(au[0]), float(au[1]), float(au[2]), float(au[3]),
        ]
        return cst
    except Exception:
        return None


def fit_cst_from_file(dat_filepath):
    """Loads a Selig .dat file and fits 8 CST coefficients."""
    try:
        coords = np.loadtxt(dat_filepath, skiprows=1)
        return fit_cst_from_coordinates(coords)
    except Exception:
        return None
