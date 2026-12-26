# Aero-AI CST

**Physics-Informed Aerodynamic Surrogate & 8-Parameter CST Inverse Airfoil Design Engine**

A machine learning surrogate and evolutionary inverse-design system for **low-Reynolds-number UAV airfoils** ($Re \approx 3\times10^4$ to $5\times10^5$), grounded in experimental wind-tunnel measurements from the **UIUC Low-Speed Airfoil Database** and parameterized via **8-coefficient Class-Shape Transformation (CST / Kulfan)**.

---

## Key Capabilities

- **8-Parameter CST Geometry Engine (`src/cst_airfoil.py`)**: Represents arbitrary 2D airfoil upper and lower surfaces using 3rd-order Bernstein polynomials ($4$ lower + $4$ upper weights), guaranteeing smooth round leading edges and sharp trailing edges.
- **Physics-Informed Smooth Neural Surrogates (`src/train_cst_surrogate.py`)**: Uses a 5-seed bagged ensemble of smooth `tanh` MLPs (`(128, 128, 64)`) trained on **clean, unmodified UIUC wind-tunnel configurations** (4,554 rows across 79 airfoils, excluding flapped/tripped/Gurney-flap runs). Predicts lift ($C_l$), log-drag ($\ln C_d \rightarrow C_d$), and quarter-chord pitching moment ($C_m$) from 17 engineered features combining CST weights, Reynolds scaling ($\log_{10} Re$, $1/\sqrt{Re}$), incidence ($\alpha$, $\alpha^2$), and camber/thickness-incidence couplings.
- **Manifold-Constrained Inverse Shape Optimizer (`src/optimize_airfoil.py`)**: Couples **Differential Evolution** (seeded on valid UIUC airfoils) with smooth **L-BFGS-B** gradient refinement, enforcing surface smoothness (non-waviness) and Mahalanobis/nearest-neighbor manifold regularization so every synthesized `.dat` airfoil is physically realistic.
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
│       └── airfoil_features_cst.csv      # 4,554 clean rows with 8 CST weights & physics features
├── models/
│   ├── airfoil_cst_surrogate.pkl         # Primary CST-8 smooth MLP ensemble (cst_surrogate_v3)
│   ├── airfoil_geometry_surrogate.pkl    # Active geometry surrogate (CST-8 v3)
│   ├── airfoil_mlp_pipeline.pkl          # Baseline MLP (256-128-64) for named airfoils
│   └── airfoil_xgboost_bundle.pkl        # Baseline XGBoost for named airfoils
├── web/
│   └── static/                 # Frontend UI (index.html, app.js, style.css)
├── outputs/                    # Generated optimization runs & benchmark summary
└── docs/                       # Reference paper PDF, extracted text & IEEE manuscripts
```

---

## Model Architecture & Performance

The active surrogate (`models/airfoil_cst_surrogate.pkl`, `cst_surrogate_v3`) is a **5-seed bagged ensemble (`VotingRegressor`) of smooth `(128, 128, 64)` `tanh` MLPs** trained on **4,554 clean unmodified wind-tunnel points across 79 airfoils**, evaluated via **5-fold `GroupKFold` by airfoil** (testing generalization on completely unseen airfoils with zero angle-of-attack leakage):

| Target | Architecture | 5-Fold Unseen Airfoil $R^2$ | RMSE | MAE |
| :--- | :--- | :---: | :---: | :---: |
| **$C_l$ (Lift)** | 5-seed `tanh` MLP `(128, 128, 64)` | **0.9807** | 0.07266 | 0.05240 |
| **$C_d$ (Drag, $\ln C_d$ target)** | 5-seed `tanh` MLP `(128, 128, 64)` | **0.6874** | 0.00829 | 0.00341 *(Cruise $\le 0.04$: **0.00225**)* |
| **$C_m$ (Moment)** | 5-seed `tanh` MLP `(128, 128, 64)` | **0.8775** | 0.01675 | 0.01182 |

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/Keter-main/Aero-CST.git
cd Aero-CST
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
