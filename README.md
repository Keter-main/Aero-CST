# Aero-AI CST

**Physics-Informed Aerodynamic Surrogate & 8-Parameter CST Inverse Airfoil Design Engine**

A machine learning surrogate and evolutionary inverse-design system for **low-Reynolds-number UAV airfoils** ($Re \approx 3\times10^4$ to $5\times10^5$), grounded in experimental wind-tunnel measurements from the **UIUC Low-Speed Airfoil Database** and parameterized via **8-coefficient Class-Shape Transformation (CST / Kulfan)**.

---

## Key Capabilities

- **8-Parameter CST Geometry Engine (`src/cst_airfoil.py`)**: Represents arbitrary 2D airfoil upper and lower surfaces using 3rd-order Bernstein polynomials ($4$ lower + $4$ upper weights), guaranteeing smooth round leading edges and sharp trailing edges.
- **Physics-Informed XGBoost Surrogates (`src/train_cst_surrogate.py`)**: Predicts lift ($C_l$), drag ($C_d$), and quarter-chord pitching moment ($C_m$) from 17 engineered features combining CST weights, Reynolds scaling ($\log_{10} Re$, $1/\sqrt{Re}$), incidence ($\alpha$, $\alpha^2$), and camber/thickness-incidence couplings.
- **Global + Local Inverse Shape Optimizer (`src/optimize_airfoil.py`)**: Couples **Differential Evolution** with **L-BFGS-B** refinement to synthesize custom Selig `.dat` airfoils for single objectives (`max_ld`, `max_cl`, `min_cd`, `max_endurance`, `max_range`, `min_cm`, `target_cl`, `max_cd`) or multi-target constraints ($C_l, C_d, C_m, L/D$).
- **Interactive FastAPI Web Studio (`app.py` + `web/static/`)**: Browser dashboard with mission presets, live 2D airfoil geometry & polar plotting, requirement compliance scoring, and downloadable `.dat`, `.csv`, `.json`, `.png`, and engineering reports.

---

## Project Structure

```text
.
├── app.py                      # FastAPI web server & REST API entrypoint
├── requirements.txt            # Python dependencies
├── README.md
├── src/
│   ├── paths.py                # Centralized repo-relative path configuration
│   ├── cst_airfoil.py          # 8-parameter CST parameterization & coordinate fitting
│   ├── build_dataset.py        # UIUC LFT/DRG wind-tunnel parser & polar aligner
│   ├── train_cst_surrogate.py  # Primary 8-CST XGBoost surrogate trainer (group-split)
│   ├── train_geometry_model.py # Legacy 4-parameter geometry surrogate trainer
│   ├── train_model.py          # Baseline designated-profile MLP & XGBoost trainer
│   ├── optimize_airfoil.py     # Inverse design engine (Differential Evolution + L-BFGS-B)
│   └── predict.py              # CLI inference tool (named airfoil, geometry, or .dat)
├── data/
│   ├── raw/
│   │   ├── LFT/                # 144 UIUC lift & pitching-moment test files (.LFT)
│   │   ├── DRG/                # 131 UIUC wake-rake drag test files (.DRG)
│   │   └── coord_seligFmt/     # 1,665 Selig-format airfoil coordinate files (.dat)
│   └── processed/
│       ├── airfoil_dataset.csv           # 37,949 raw parsed wind-tunnel rows (90 airfoils)
│       ├── airfoil_polars_aligned.csv    # 6,747 aligned (Cl, Cd, Cm) polar rows (86 airfoils)
│       ├── airfoil_features_geometry.csv # 6,251 rows with 4 geometric features (81 airfoils)
│       └── airfoil_features_cst.csv      # 6,251 rows with 8 CST weights & physics features
├── models/
│   ├── airfoil_cst_surrogate.pkl         # Primary CST-8 XGBoost surrogate bundle
│   ├── airfoil_geometry_surrogate.pkl    # Active geometry surrogate (CST-8 v2)
│   ├── airfoil_mlp_pipeline.pkl          # Baseline MLP (256-128-64) for named airfoils
│   └── airfoil_xgboost_bundle.pkl        # Baseline XGBoost for named airfoils
├── web/
│   └── static/                 # Frontend UI (index.html, app.js, style.css)
├── outputs/                    # Generated optimization runs & benchmark summary
└── docs/                       # Reference paper PDF, extracted text & IEEE manuscripts
```

---

## Model Architecture & Performance

The active surrogate (`models/airfoil_cst_surrogate.pkl`, `cst_surrogate_v2`) uses three dedicated `XGBRegressor` models evaluated via a **group-level 85/15 airfoil split** (testing generalization on completely unseen airfoils with zero angle-of-attack leakage):

| Target | Estimators | Max Depth | Learning Rate | Held-Out Unseen Airfoil $R^2$ | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$C_l$ (Lift)** | 500 | 7 | 0.05 | **0.9480** | 0.11287 | 0.08676 |
| **$C_d$ (Drag)** | 500 | 7 | 0.05 | **0.6180** | 0.00866 | 0.00468 |
| **$C_m$ (Moment)** | 400 | 6 | 0.05 | **0.4677** | 0.03344 | 0.02513 |

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Keter-main/aero-ai-cst.git
cd aero-ai-cst
pip install -r requirements.txt
```

### 2. Launch the Web Studio
```bash
python app.py
```
Open **http://127.0.0.1:8000** in your browser.

### 3. Run Inverse Optimization via CLI
```bash
# Maximize L/D at Re = 150,000
python src/optimize_airfoil.py --objective max_ld --reynolds 150000 --name "Glider_Test"

# Multi-target inverse design
python src/optimize_airfoil.py --mode targets --target_cl 0.85 --target_cd 0.014 --target_ld 60 --reynolds 100000
```

### 4. Run Point / Polar Predictions via CLI
```bash
python src/predict.py --airfoil "SD7037 (B)" --reynolds 100000 --alpha 4.0 --polar
python src/predict.py --geom --t_max 0.12 --c_max 0.04 --reynolds 120000 --alpha 3.5
```

### 5. Rebuild Datasets & Retrain Surrogate
```bash
python src/build_dataset.py
python src/train_cst_surrogate.py
```
