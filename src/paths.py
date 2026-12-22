"""Centralized filesystem paths resolved relative to the repository root."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

LFT_DIR = RAW_DATA_DIR / "LFT"
DRG_DIR = RAW_DATA_DIR / "DRG"
COORD_DIR = RAW_DATA_DIR / "coord_seligFmt"

DATASET_CSV = PROCESSED_DATA_DIR / "airfoil_dataset.csv"
ALIGNED_POLARS_CSV = PROCESSED_DATA_DIR / "airfoil_polars_aligned.csv"
FEATURES_GEOMETRY_CSV = PROCESSED_DATA_DIR / "airfoil_features_geometry.csv"
FEATURES_CST_CSV = PROCESSED_DATA_DIR / "airfoil_features_cst.csv"

MODELS_DIR = ROOT_DIR / "models"
CST_SURROGATE_MODEL = MODELS_DIR / "airfoil_cst_surrogate.pkl"
GEOM_SURROGATE_MODEL = MODELS_DIR / "airfoil_geometry_surrogate.pkl"
MLP_PIPELINE_MODEL = MODELS_DIR / "airfoil_mlp_pipeline.pkl"
XGB_BUNDLE_MODEL = MODELS_DIR / "airfoil_xgboost_bundle.pkl"

OUTPUTS_DIR = ROOT_DIR / "outputs"
WEB_STATIC_DIR = ROOT_DIR / "web" / "static"
