"""
app.py
FastAPI Server & Web UI Backend for AI Airfoil Inverse Design & Aerodynamic Synthesis.
"""

import os
import glob
import json
import matplotlib
matplotlib.use("Agg")
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from src.optimize_airfoil import (
    load_surrogate_bundle,
    optimize_geometry,
    save_structured_run_outputs,
    generate_airfoil_coordinates,
    compute_polar_sweep,
    predict_aerodynamics,
)
from src.paths import OUTPUTS_DIR, WEB_STATIC_DIR

app = FastAPI(
    title="Aero-AI CST: Inverse Airfoil Design & Synthesis Engine",
    description="Physics-Informed Aerodynamic Surrogate Optimization & Selig 2D Surface Generator",
    version="2.0.0",
)

# Load AI surrogate model at startup
SURROGATE_BUNDLE = load_surrogate_bundle()

# Ensure directories exist
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(WEB_STATIC_DIR, exist_ok=True)

# Mount outputs for direct static file viewing
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="static")


class OptimizeRequest(BaseModel):
    mode: str = Field(default="objective", description="Design mode: 'objective' or 'targets'")
    objective: str = Field(default="max_ld", description="Objective for direct optimization: max_ld, max_cl, min_cd, max_cd, max_endurance, max_range, min_cm, target_cl")
    targets: Optional[Dict[str, Any]] = Field(default=None, description="Multi-target dictionary: {'cl': {'value': 0.85, 'op': '='}, 'cd': {'value': 0.014, 'op': '<='}}")
    target_cl: Optional[float] = Field(default=None, description="Direct target Cl")
    target_cd: Optional[float] = Field(default=None, description="Direct target Cd")
    target_ld: Optional[float] = Field(default=None, description="Direct target L/D")
    target_cm: Optional[float] = Field(default=None, description="Direct target Cm")
    target_cl_op: Optional[str] = Field(default="=", description="Cl operator: =, <=, >=")
    target_cd_op: Optional[str] = Field(default="<=", description="Cd operator: <=, =, >=")
    target_ld_op: Optional[str] = Field(default=">=", description="L/D operator: >=, =, <=")
    target_cm_op: Optional[str] = Field(default="=", description="Cm operator: =, >=, <=")
    reynolds: float = Field(default=100000.0, ge=20000.0, le=600000.0, description="Operating Reynolds number")
    min_thickness: float = Field(default=0.08, ge=0.03, le=0.25, description="Min thickness ratio (t/c)")
    max_thickness: float = Field(default=0.16, ge=0.05, le=0.30, description="Max thickness ratio (t/c)")
    min_camber: float = Field(default=0.00, ge=0.00, le=0.15, description="Min camber ratio (c/c)")
    max_camber: float = Field(default=0.10, ge=0.00, le=0.15, description="Max camber ratio (c/c)")
    min_xt: Optional[float] = Field(default=0.15, ge=0.05, le=0.45)
    max_xt: Optional[float] = Field(default=0.45, ge=0.15, le=0.55)
    min_xc: Optional[float] = Field(default=0.20, ge=0.10, le=0.60)
    max_xc: Optional[float] = Field(default=0.60, ge=0.30, le=0.70)
    alpha_min: float = Field(default=-2.0, ge=-8.0, le=5.0)
    alpha_max: float = Field(default=15.0, ge=2.0, le=16.0)
    fixed_alpha: Optional[float] = Field(default=None)
    design_name: Optional[str] = Field(default=None)


@app.get("/")
def get_index():
    """Serves the main application UI."""
    return FileResponse(str(WEB_STATIC_DIR / "index.html"))


@app.get("/api/presets")
def get_presets():
    """Returns curated industrial aerospace and UAV target requirement presets."""
    return [
        {
            "id": "long_endurance_uav",
            "name": "Long-Endurance UAV",
            "icon": "⏱️",
            "desc": "High lift with strictly bounded laminar drag for solar/battery drone loiter.",
            "reynolds": 100000,
            "targets": {
                "cl": {"value": 0.85, "op": "=", "weight": 1.2},
                "cd": {"value": 0.014, "op": "<=", "weight": 1.0},
                "ld": {"value": 60.0, "op": ">=", "weight": 1.0},
            },
            "min_thickness": 0.08,
            "max_thickness": 0.14,
            "max_camber": 0.08,
        },
        {
            "id": "heavy_lift_stol",
            "name": "Heavy Lift / STOL",
            "icon": "🚀",
            "desc": "Aggressive lift coefficient for short takeoff runs and maximum cargo capacity.",
            "reynolds": 120000,
            "targets": {
                "cl": {"value": 1.25, "op": ">=", "weight": 1.5},
                "cd": {"value": 0.022, "op": "<=", "weight": 0.8},
            },
            "min_thickness": 0.10,
            "max_thickness": 0.18,
            "max_camber": 0.10,
        },
        {
            "id": "high_speed_dash",
            "name": "High-Speed Dash / Racer",
            "icon": "🏎️",
            "desc": "Ultra-low profile drag section for fast cruise and minimal energy burn at low lift.",
            "reynolds": 250000,
            "targets": {
                "cl": {"value": 0.40, "op": "=", "weight": 1.0},
                "cd": {"value": 0.009, "op": "<=", "weight": 1.5},
            },
            "min_thickness": 0.06,
            "max_thickness": 0.11,
            "max_camber": 0.04,
        },
        {
            "id": "tailless_flying_wing",
            "name": "Tailless Flying Wing",
            "icon": "🦅",
            "desc": "Reflexed stability section driving quarter-chord pitching moment near zero.",
            "reynolds": 150000,
            "targets": {
                "cl": {"value": 0.60, "op": "=", "weight": 1.0},
                "cm": {"value": -0.015, "op": ">=", "weight": 1.5},
                "cd": {"value": 0.013, "op": "<=", "weight": 1.0},
            },
            "min_thickness": 0.09,
            "max_thickness": 0.13,
            "max_camber": 0.06,
        },
        {
            "id": "drone_cruise",
            "name": "Standard Drone Cruise",
            "icon": "🛩️",
            "desc": "Clean low-drag cruise section for small quadplane and fixed-wing drones.",
            "reynolds": 150000,
            "targets": {
                "cl": {"value": 0.50, "op": "=", "weight": 1.2},
                "cd": {"value": 0.010, "op": "<=", "weight": 1.0},
            },
            "min_thickness": 0.07,
            "max_thickness": 0.13,
            "max_camber": 0.06,
        },
        {
            "id": "micro_uav_50k",
            "name": "Micro UAV (50k Re)",
            "icon": "🐝",
            "desc": "Ultra-low Reynolds number section tailored for laminar reattachment.",
            "reynolds": 50000,
            "targets": {
                "cl": {"value": 0.75, "op": "=", "weight": 1.2},
                "cd": {"value": 0.020, "op": "<=", "weight": 1.0},
            },
            "min_thickness": 0.06,
            "max_thickness": 0.12,
            "max_camber": 0.08,
        },
        {
            "id": "extreme_stol",
            "name": "Extreme Bush STOL",
            "icon": "🌲",
            "desc": "Ultra high maximum lift coefficient section for extreme short takeoff.",
            "reynolds": 100000,
            "targets": {
                "cl": {"value": 1.50, "op": ">=", "weight": 1.5},
            },
            "min_thickness": 0.11,
            "max_thickness": 0.18,
            "max_camber": 0.10,
        },
    ]


@app.get("/api/objectives")
def get_objectives():
    """Returns available optimization objectives and explanations."""
    return [
        {
            "id": "max_ld",
            "name": "Maximum Efficiency (L/D)",
            "icon": "⚡",
            "badge": "Glide & Efficiency",
            "desc": "Maximizes lift-to-drag ratio for maximum glide ratio and minimal descent angle.",
            "formula": "max(Cl / Cd)",
            "use_case": "Sailplanes, long-endurance drones, soaring UAVs",
        },
        {
            "id": "max_cl",
            "name": "Maximum Lift (Cl)",
            "icon": "🚀",
            "badge": "Heavy Lift / STOL",
            "desc": "Maximizes peak lift coefficient for low stall speeds and short takeoff runs.",
            "formula": "max(Cl)",
            "use_case": "Cargo UAVs, Bush planes, Agricultural drones",
        },
        {
            "id": "min_cd",
            "name": "Minimum Profile Drag (Cd)",
            "icon": "🏎️",
            "badge": "Speed & Dash",
            "desc": "Minimizes drag while sustaining level-flight lift (Cl >= 0.20).",
            "formula": "min(Cd)",
            "use_case": "High-speed racing drones, dash aircraft, pylon racers",
        },
        {
            "id": "max_endurance",
            "name": "Maximum Loiter Time",
            "icon": "⏱️",
            "badge": "Battery & Solar Endurance",
            "desc": "Maximizes propeller loiter parameter Cl^1.5 / Cd for maximum hours airborne per watt-hour.",
            "formula": "max(Cl^1.5 / Cd)",
            "use_case": "Solar UAVs, surveillance drones, atmospheric satellites",
        },
        {
            "id": "max_range",
            "name": "Maximum Cruise Range",
            "icon": "✈️",
            "badge": "Long-Distance Cruise",
            "desc": "Maximizes cruise range parameter Cl^0.5 / Cd for maximum flight distance per energy unit.",
            "formula": "max(Cl^0.5 / Cd)",
            "use_case": "Cross-country UAVs, transit drones, mapping platforms",
        },
        {
            "id": "min_cm",
            "name": "Pitch Stability (Tailless)",
            "icon": "🦅",
            "badge": "Flying Wings",
            "desc": "Drives quarter-chord pitching moment |Cm| towards zero with reflexed camber.",
            "formula": "min(|Cm|)",
            "use_case": "Flying wings, B-2 style tailless airframes, delta wings",
        },
        {
            "id": "target_cl",
            "name": "Custom Target Lift",
            "icon": "🎯",
            "badge": "Tailored Cruise",
            "desc": "Delivers exact cruise lift coefficient Cl while minimizing profile drag.",
            "formula": "min(Cd) @ Cl = Cl_target",
            "use_case": "Commercial wing sections, fixed wing-loading mission profiles",
        },
        {
            "id": "max_cd",
            "name": "Maximum Drag (Airbrake)",
            "icon": "🛑",
            "badge": "Aerodynamic Braking",
            "desc": "Maximizes drag coefficient for dive recovery and airspeed retardation.",
            "formula": "max(Cd)",
            "use_case": "Airbrakes, spoilers, descent control surfaces",
        },
    ]


@app.post("/api/optimize")
def run_optimization(req: OptimizeRequest):
    """
    Executes inverse design optimization (either target requirements or direct objective),
    creates structured files in 'outputs/<run_name>/', and returns full datasets for live rendering.
    """
    try:
        # Build targets dictionary if passed or if individual target fields are set
        targets = req.targets if req.targets else {}

        if req.target_cl is not None:
            targets["cl"] = {"value": float(req.target_cl), "op": req.target_cl_op or "=", "weight": 1.0}
        if req.target_cd is not None:
            targets["cd"] = {"value": float(req.target_cd), "op": req.target_cd_op or "<=", "weight": 1.0}
        if req.target_ld is not None:
            targets["ld"] = {"value": float(req.target_ld), "op": req.target_ld_op or ">=", "weight": 1.0}
        if req.target_cm is not None:
            targets["cm"] = {"value": float(req.target_cm), "op": req.target_cm_op or "=", "weight": 1.0}

        mode = req.mode
        if targets:
            mode = "targets"

        res = optimize_geometry(
            SURROGATE_BUNDLE,
            objective=req.objective,
            mode=mode,
            targets=targets,
            reynolds=req.reynolds,
            target_cl=req.target_cl if req.target_cl is not None else 0.80,
            min_thickness=req.min_thickness,
            max_thickness=req.max_thickness,
            min_camber=req.min_camber,
            max_camber=req.max_camber,
            min_xt=req.min_xt if req.min_xt is not None else 0.15,
            max_xt=req.max_xt if req.max_xt is not None else 0.45,
            min_xc=req.min_xc if req.min_xc is not None else 0.20,
            max_xc=req.max_xc if req.max_xc is not None else 0.60,
            alpha_min=req.alpha_min,
            alpha_max=req.alpha_max,
            fixed_alpha=req.fixed_alpha,
        )

        outputs = save_structured_run_outputs(
            res,
            SURROGATE_BUNDLE,
            design_name=req.design_name,
        )

        cst_coeffs = res.get("cst_coefficients")
        if cst_coeffs:
            coords, x_chord, yc, yt = generate_airfoil_coordinates(
                cst_coeffs, n_points=160
            )
            polar_df = compute_polar_sweep(
                SURROGATE_BUNDLE,
                cst_coeffs,
                res["reynolds"],
            )
        else:
            coords, x_chord, yc, yt = generate_airfoil_coordinates(
                res["t_max"], res["x_t"], res["c_max"], res["x_c"], n_points=160
            )
            polar_df = compute_polar_sweep(
                SURROGATE_BUNDLE,
                res["t_max"],
                res["x_t"],
                res["c_max"],
                res["x_c"],
                res["reynolds"],
            )

        run_id = os.path.basename(outputs["run_dir"])

        return {
            "status": "success",
            "run_id": run_id,
            "run_dir": outputs["run_dir"],
            "mode": res.get("mode", "objective"),
            "targets": res.get("targets", {}),
            "compliance": res.get("compliance"),
            "summary": outputs["summary"],
            "geometry": {
                "method": "cst",
                "cst_coefficients": res.get("cst_coefficients"),
                "cst_lower": res.get("cst_lower"),
                "cst_upper": res.get("cst_upper"),
                "t_max": res["t_max"],
                "x_t": res["x_t"],
                "c_max": res["c_max"],
                "x_c": res["x_c"],
                "r_le": res.get("r_le"),
                "coordinates": coords.tolist(),
                "camber_line": [{"x": float(x), "yc": float(y)} for x, y in zip(x_chord, yc)],
            },
            "performance": {
                "alpha": res["alpha"],
                "cl": res["Cl"],
                "cd": res["Cd"],
                "cm": res["Cm"],
                "ld": res["L/D"],
                "endurance": res["endurance"],
                "range_factor": res["range_factor"],
            },
            "polar_sweep": polar_df.to_dict(orient="records"),
            "artifacts": {
                "dat_url": f"/outputs/{run_id}/airfoil.dat",
                "plot_url": f"/outputs/{run_id}/airfoil_performance.png",
                "csv_url": f"/outputs/{run_id}/polar_data.csv",
                "json_url": f"/outputs/{run_id}/design_summary.json",
                "report_url": f"/outputs/{run_id}/report.txt",
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/runs")
def list_past_runs():
    """Returns a list of all structured past runs in 'outputs/'."""
    runs = []
    if not os.path.exists(OUTPUTS_DIR):
        return []

    for item in sorted(os.listdir(OUTPUTS_DIR), reverse=True):
        full_dir = os.path.join(OUTPUTS_DIR, item)
        if os.path.isdir(full_dir):
            summary_file = os.path.join(full_dir, "design_summary.json")
            if os.path.exists(summary_file):
                try:
                    with open(summary_file, "r") as f:
                        meta = json.load(f)
                    compliance = meta.get("compliance") or {}
                    runs.append({
                        "run_id": item,
                        "design_name": meta.get("design_name", item),
                        "timestamp": meta.get("timestamp", ""),
                        "mode": meta.get("mode", "objective"),
                        "objective": meta.get("objective", ""),
                        "reynolds": meta.get("reynolds", 0),
                        "cl": meta.get("performance", {}).get("lift_cl", 0),
                        "cd": meta.get("performance", {}).get("drag_cd", 0),
                        "ld": meta.get("performance", {}).get("efficiency_ld", 0),
                        "match_score": compliance.get("overall_score") if compliance else None,
                        "dat_url": f"/outputs/{item}/airfoil.dat",
                        "plot_url": f"/outputs/{item}/airfoil_performance.png",
                        "csv_url": f"/outputs/{item}/polar_data.csv",
                    })
                except Exception:
                    pass
    return runs


@app.get("/api/runs/{run_id}")
def get_run_details(run_id: str):
    """Retrieves full details and coordinates of a past run."""
    run_dir = os.path.join(OUTPUTS_DIR, run_id)
    if not os.path.exists(run_dir):
        raise HTTPException(status_code=404, detail="Run not found")

    summary_file = os.path.join(run_dir, "design_summary.json")
    if not os.path.exists(summary_file):
        raise HTTPException(status_code=404, detail="Design summary missing")

    with open(summary_file, "r") as f:
        meta = json.load(f)

    geo = meta.get("geometry", {})
    t_max = geo.get("max_thickness_ratio", 0.10)
    x_t = geo.get("thickness_loc_chord_ratio", 0.30)
    c_max = geo.get("max_camber_ratio", 0.04)
    x_c = geo.get("camber_loc_chord_ratio", 0.45)
    reynolds = meta.get("reynolds", 100000.0)

    cst_meta = meta.get("cst_parameterization")
    cst_coeffs = cst_meta.get("cst_all") if cst_meta else None

    if cst_coeffs:
        coords, x_chord, yc, _ = generate_airfoil_coordinates(cst_coeffs, n_points=160)
        polar_df = compute_polar_sweep(SURROGATE_BUNDLE, cst_coeffs, reynolds)
    else:
        coords, x_chord, yc, _ = generate_airfoil_coordinates(t_max, x_t, c_max, x_c, n_points=160)
        polar_df = compute_polar_sweep(SURROGATE_BUNDLE, (t_max, x_t, c_max, x_c), reynolds)

    return {
        "status": "success",
        "run_id": run_id,
        "summary": meta,
        "geometry": {
            "method": "cst" if cst_coeffs else "naca",
            "cst_coefficients": cst_coeffs,
            "t_max": t_max,
            "x_t": x_t,
            "c_max": c_max,
            "x_c": x_c,
            "coordinates": coords.tolist(),
            "camber_line": [{"x": float(x), "yc": float(y)} for x, y in zip(x_chord, yc)],
        },
        "performance": meta.get("performance", {}),
        "polar_sweep": polar_df.to_dict(orient="records"),
        "artifacts": {
            "dat_url": f"/outputs/{run_id}/airfoil.dat",
            "plot_url": f"/outputs/{run_id}/airfoil_performance.png",
            "csv_url": f"/outputs/{run_id}/polar_data.csv",
            "json_url": f"/outputs/{run_id}/design_summary.json",
            "report_url": f"/outputs/{run_id}/report.txt",
        },
    }


if __name__ == "__main__":
    print("\nStarting Aero-AI CST Web Server on http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
