"""
build_dataset.py
Extracts aerodynamic polar data from UIUC LFT and DRG wind tunnel test files,
sorts them into a single comprehensive CSV dataset, and generates an aligned
dataset for AI/ML model training.
"""

import os
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.paths import LFT_DIR, DRG_DIR, DATASET_CSV, ALIGNED_POLARS_CSV, PROCESSED_DATA_DIR


def parse_uiuc_file(file_path):
    """
    Parses a UIUC aerodynamic test file (.LFT or .DRG).
    Returns metadata and list of data blocks.
    """
    with open(file_path, "r", errors="ignore") as f:
        lines = f.readlines()

    airfoil = ""
    builder = ""
    comment = ""
    blocks = []

    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()
        if line.startswith("Airfoil:"):
            airfoil = line[len("Airfoil:"):].strip()
        elif line.startswith("Builder:"):
            builder = line[len("Builder:"):].strip()
        elif line.startswith("Comment:"):
            comment = line[len("Comment:"):].strip()
        elif line.startswith("Average Reynolds #:"):
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            if i >= n:
                break
            try:
                re_val = float(lines[i].strip().split()[0])
            except (ValueError, IndexError):
                re_val = np.nan

            n_alpha = None
            i += 1
            while i < n:
                s = lines[i].strip()
                if s.startswith("Number of angles of attack:"):
                    i += 1
                    while i < n and not lines[i].strip():
                        i += 1
                    try:
                        n_alpha = int(lines[i].strip().split()[0])
                    except (ValueError, IndexError):
                        pass
                    break
                elif "alpha" in s.lower() and "/" in s:
                    break
                i += 1

            while i < n and not ("alpha" in lines[i].lower() and "/" in lines[i]):
                i += 1
            i += 1  # Skip header line

            rows = []
            while i < n:
                s = lines[i].strip()
                if not s:
                    if i + 1 < n and (
                        lines[i + 1].strip().startswith("Average")
                        or lines[i + 1].strip().startswith("Airfoil")
                    ):
                        i += 1
                        break
                    i += 1
                    continue
                if (
                    s.startswith("Tabulated")
                    or s.startswith("Average Reynolds")
                    or s.startswith("Airfoil:")
                ):
                    break
                parts = s.split()
                try:
                    vals = [float(p) for p in parts]
                    rows.append(vals)
                except ValueError:
                    pass
                i += 1

            blocks.append({
                "reynolds": re_val,
                "n_alpha": n_alpha,
                "rows": rows,
            })
            continue
        i += 1

    return {
        "airfoil": airfoil,
        "builder": builder,
        "comment": comment,
        "blocks": blocks,
    }


def build_unified_dataset(lft_dir=str(LFT_DIR), drg_dir=str(DRG_DIR)):
    """
    Parses all files from LFT and DRG directories, standardizes them,
    and returns a combined sorted pandas DataFrame.
    """
    records = []

    # 1. Process LFT files (alpha, Cl, Cm)
    if os.path.exists(lft_dir):
        lft_files = sorted([f for f in os.listdir(lft_dir) if f.endswith(".LFT")])
        for filename in lft_files:
            model_code = os.path.splitext(filename)[0]
            file_path = os.path.join(lft_dir, filename)
            parsed = parse_uiuc_file(file_path)

            for block in parsed["blocks"]:
                re_val = block["reynolds"]
                rows = block["rows"]
                if not rows:
                    continue

                alphas = [r[0] for r in rows]
                max_alpha_idx = int(np.argmax(alphas))

                for idx, r in enumerate(rows):
                    alpha, cl, cm = r[0], r[1], r[2]
                    direction = "pitch_up" if idx <= max_alpha_idx else "pitch_down"
                    records.append({
                        "airfoil": parsed["airfoil"],
                        "model_code": model_code,
                        "reynolds": re_val,
                        "alpha": alpha,
                        "cl": cl,
                        "cd": np.nan,
                        "cm": cm,
                        "cd_span1": np.nan,
                        "cd_span2": np.nan,
                        "cd_span3": np.nan,
                        "cd_span4": np.nan,
                        "source": "LFT",
                        "sweep_direction": direction,
                        "builder": parsed["builder"],
                        "comment": parsed["comment"],
                    })

    # 2. Process DRG files (alpha, Cl, Cd, 4 spanwise Cd's)
    if os.path.exists(drg_dir):
        drg_files = sorted([f for f in os.listdir(drg_dir) if f.endswith(".DRG")])
        for filename in drg_files:
            model_code = os.path.splitext(filename)[0]
            file_path = os.path.join(drg_dir, filename)
            parsed = parse_uiuc_file(file_path)

            for block in parsed["blocks"]:
                re_val = block["reynolds"]
                rows = block["rows"]
                for r in rows:
                    alpha, cl, cd = r[0], r[1], r[2]
                    cd_s1 = r[3] if len(r) > 3 else np.nan
                    cd_s2 = r[4] if len(r) > 4 else np.nan
                    cd_s3 = r[5] if len(r) > 5 else np.nan
                    cd_s4 = r[6] if len(r) > 6 else np.nan
                    records.append({
                        "airfoil": parsed["airfoil"],
                        "model_code": model_code,
                        "reynolds": re_val,
                        "alpha": alpha,
                        "cl": cl,
                        "cd": cd,
                        "cm": np.nan,
                        "cd_span1": cd_s1,
                        "cd_span2": cd_s2,
                        "cd_span3": cd_s3,
                        "cd_span4": cd_s4,
                        "source": "DRG",
                        "sweep_direction": "pitch_up",
                        "builder": parsed["builder"],
                        "comment": parsed["comment"],
                    })

    df = pd.DataFrame(records)

    # Sort comprehensively: airfoil, model_code, reynolds, alpha, source, sweep_direction
    df = df.sort_values(
        by=["airfoil", "model_code", "reynolds", "alpha", "source", "sweep_direction"],
        ascending=[True, True, True, True, True, True],
    ).reset_index(drop=True)

    return df


def build_aligned_polars_dataset(lft_dir=str(LFT_DIR), drg_dir=str(DRG_DIR)):
    """
    Builds an aligned polar dataset where each row corresponds to a DRG measurement
    (alpha, Cl, Cd, spanwise Cd's) with the pitching moment Cm interpolated from the
    corresponding LFT run for the same nominal Reynolds number.
    This gives complete, non-null (alpha, Re, Cl, Cd, Cm) records ideal for multi-task
    neural networks or regression models.
    """
    aligned_records = []

    drg_files = sorted([f for f in os.listdir(drg_dir) if f.endswith(".DRG")])
    for filename in drg_files:
        model_code = os.path.splitext(filename)[0]
        drg_path = os.path.join(drg_dir, filename)
        lft_path = os.path.join(lft_dir, filename.replace(".DRG", ".LFT"))

        drg_data = parse_uiuc_file(drg_path)
        lft_data = parse_uiuc_file(lft_path) if os.path.exists(lft_path) else None

        for d_block in drg_data["blocks"]:
            d_re = d_block["reynolds"]
            d_rows = d_block["rows"]
            if not d_rows:
                continue

            # Find matching LFT block (within 10% Re difference)
            matched_lft_block = None
            if lft_data:
                cand = [
                    l_b
                    for l_b in lft_data["blocks"]
                    if abs(l_b["reynolds"] - d_re) / d_re < 0.10
                ]
                if cand:
                    matched_lft_block = min(cand, key=lambda b: abs(b["reynolds"] - d_re))

            # Prepare LFT interpolator for Cm if available
            lft_interp_alpha = None
            lft_interp_cm = None
            if matched_lft_block and matched_lft_block["rows"]:
                l_alphas = np.array([r[0] for r in matched_lft_block["rows"]])
                l_cms = np.array([r[2] for r in matched_lft_block["rows"]])
                # Use monotonic pitch-up segment for clean interpolation
                max_idx = int(np.argmax(l_alphas))
                lft_interp_alpha = l_alphas[: max_idx + 1]
                lft_interp_cm = l_cms[: max_idx + 1]

                # Sort by alpha for np.interp
                sort_idx = np.argsort(lft_interp_alpha)
                lft_interp_alpha = lft_interp_alpha[sort_idx]
                lft_interp_cm = lft_interp_cm[sort_idx]

            for r in d_rows:
                alpha, cl, cd = r[0], r[1], r[2]
                cd_s1 = r[3] if len(r) > 3 else np.nan
                cd_s2 = r[4] if len(r) > 4 else np.nan
                cd_s3 = r[5] if len(r) > 5 else np.nan
                cd_s4 = r[6] if len(r) > 6 else np.nan

                cm_val = np.nan
                if (
                    lft_interp_alpha is not None
                    and lft_interp_alpha[0] <= alpha <= lft_interp_alpha[-1]
                ):
                    cm_val = float(np.interp(alpha, lft_interp_alpha, lft_interp_cm))

                aligned_records.append({
                    "airfoil": drg_data["airfoil"],
                    "model_code": model_code,
                    "reynolds": d_re,
                    "alpha": alpha,
                    "cl": cl,
                    "cd": cd,
                    "cm": cm_val,
                    "cd_span1": cd_s1,
                    "cd_span2": cd_s2,
                    "cd_span3": cd_s3,
                    "cd_span4": cd_s4,
                    "builder": drg_data["builder"],
                    "comment": drg_data["comment"],
                })

    df_aligned = pd.DataFrame(aligned_records)
    df_aligned = df_aligned.sort_values(
        by=["airfoil", "model_code", "reynolds", "alpha"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    return df_aligned


def main():
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    print("Parsing LFT and DRG datasets...")
    df_all = build_unified_dataset()
    output_all_csv = str(DATASET_CSV)
    df_all.to_csv(output_all_csv, index=False)
    print(f"-> Saved comprehensive dataset: '{output_all_csv}' with {len(df_all)} rows and {df_all.shape[1]} columns.")

    print("\nBuilding aligned polar dataset (synchronized Cl, Cd, Cm)...")
    df_aligned = build_aligned_polars_dataset()
    output_aligned_csv = str(ALIGNED_POLARS_CSV)
    df_aligned.to_csv(output_aligned_csv, index=False)
    print(f"-> Saved aligned polar dataset: '{output_aligned_csv}' with {len(df_aligned)} rows.")

    # Summary
    print("\n" + "=" * 50)
    print("DATASET SUMMARY:")
    print("=" * 50)
    print(f"Total rows in airfoil_dataset.csv: {len(df_all):,}")
    print(f"  - LFT rows: {len(df_all[df_all['source'] == 'LFT']):,}")
    print(f"  - DRG rows: {len(df_all[df_all['source'] == 'DRG']):,}")
    print(f"Unique airfoils: {df_all['airfoil'].nunique()}")
    print(f"Unique model codes: {df_all['model_code'].nunique()}")
    print(f"Reynolds range: {df_all['reynolds'].min():,.0f} to {df_all['reynolds'].max():,.0f}")
    print(f"Alpha range: {df_all['alpha'].min():.2f}° to {df_all['alpha'].max():.2f}°")
    print(f"Cl range: {df_all['cl'].min():.4f} to {df_all['cl'].max():.4f}")
    print(f"Cd range: {df_all['cd'].dropna().min():.4f} to {df_all['cd'].dropna().max():.4f}")
    print(f"Cm range: {df_all['cm'].dropna().min():.4f} to {df_all['cm'].dropna().max():.4f}")
    print(f"Aligned dataset (Cl + Cd + Cm in one row): {len(df_aligned.dropna(subset=['cl', 'cd', 'cm'])):,} complete rows")
    print("=" * 50)


if __name__ == "__main__":
    main()
