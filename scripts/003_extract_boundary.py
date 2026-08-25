#!/usr/bin/env python

import argparse
import traceback
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
from skimage.measure import find_contours

warnings.filterwarnings("default")

# =========================================================
# EXTRACT BOUNDARIES
# =========================================================
def extract_boundaries_dict(seg):
    boundary_dict = {}
    labels = np.unique(seg)
    labels = labels[labels != 0]

    for lab in labels:
        contours = find_contours(seg == lab, 0.5)

        if len(contours) == 0:
            warnings.warn(f"No contour found for label {lab}")
            continue

        c = max(contours, key=len)
        boundary = [(float(x), float(y)) for y, x in c]
        boundary_dict[int(lab)] = boundary

    return boundary_dict

# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_tile(gsm_dir, cell_file):
    res_dir = gsm_dir / "mesmer_results"
    prefix = cell_file.name.replace("_cells.tif", "")
    cell_path = res_dir / cell_file.name
    nucleus_path = res_dir / f"{prefix}_nuclei.tif"
    cell_boundary_path = res_dir / f"{prefix}_cell_boundaries.parquet"
    nucleus_boundary_path = res_dir / f"{prefix}_nucleus_boundaries.parquet"

    if not cell_path.exists():
        raise FileNotFoundError(f"Missing cell segmentation: {cell_path}")
    if not nucleus_path.exists():
        raise FileNotFoundError(f"Missing nucleus segmentation: {nucleus_path}")
    if cell_boundary_path.exists() and nucleus_boundary_path.exists():
        return

    try:
        seg_cells = tiff.imread(cell_path)
        seg_nuclei = tiff.imread(nucleus_path)

        if seg_cells.ndim != 2:
            seg_cells = np.squeeze(seg_cells)
        if seg_nuclei.ndim != 2:
            seg_nuclei = np.squeeze(seg_nuclei)

        if seg_cells.ndim != 2:
            raise ValueError(f"Cell segmentation is not 2D: {cell_path}, shape={seg_cells.shape}")
        if seg_nuclei.ndim != 2:
            raise ValueError(f"Nucleus segmentation is not 2D: {nucleus_path}, shape={seg_nuclei.shape}")
        if seg_cells.shape != seg_nuclei.shape:
            raise ValueError(f"Cell/nucleus shape mismatch for {prefix}: {seg_cells.shape} vs {seg_nuclei.shape}")

        cell_boundaries = extract_boundaries_dict(seg_cells)
        nucleus_boundaries = extract_boundaries_dict(seg_nuclei)

        cell_df = pd.DataFrame([{"cell_id": cell_id, "cell_boundary": boundary} for cell_id, boundary in cell_boundaries.items()])
        nucleus_df = pd.DataFrame([{"nucleus_id": nucleus_id, "nucleus_boundary": boundary} for nucleus_id, boundary in nucleus_boundaries.items()])

        cell_df.to_parquet(cell_boundary_path, index=False)
        nucleus_df.to_parquet(nucleus_boundary_path, index=False)

    except Exception:
        traceback.print_exc()
        raise

# =========================================================
# LOAD TSV MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")
    required_columns = ["dataset", "path"]
    missing = [c for c in required_columns if c not in manifest.columns]

    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    manifest = manifest[required_columns].copy()
    manifest["dataset"] = manifest["dataset"].astype(str).str.strip()
    manifest["path"] = manifest["path"].astype(str).str.strip()
    manifest = manifest[(manifest["dataset"] != "") & (manifest["path"] != "") & (manifest["dataset"] != "nan") & (manifest["path"] != "nan")].reset_index(drop=True)

    if len(manifest) == 0:
        raise ValueError("Manifest contains no valid entries")

    if manifest["dataset"].duplicated().any():
        duplicates = manifest.loc[manifest["dataset"].duplicated(), "dataset"].tolist()
        raise ValueError(f"Duplicate dataset labels in manifest: {duplicates}")

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(root_dir, manifest_path, array_index):
    root_dir = Path(root_dir).resolve()

    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    manifest = load_manifest(manifest_path)
    job_idx = array_index - 1

    if job_idx >= len(manifest):
        raise IndexError(f"Array index {array_index} exceeds manifest entries ({len(manifest)})")

    row = manifest.iloc[job_idx]
    dataset = row["dataset"]
    gsm_dir = Path(row["path"])

    if not gsm_dir.is_absolute():
        gsm_dir = root_dir / gsm_dir

    gsm_dir = gsm_dir.resolve()

    if not gsm_dir.exists():
        raise FileNotFoundError(f"Dataset directory for '{dataset}' does not exist: {gsm_dir}")
    if not gsm_dir.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {gsm_dir}")

    res_dir = gsm_dir / "mesmer_results"

    if not res_dir.exists():
        raise FileNotFoundError(f"mesmer_results not found for '{dataset}': {res_dir}")

    cell_files = sorted(res_dir.glob("*_cells.tif"))

    if len(cell_files) == 0:
        raise FileNotFoundError(f"No cell segmentation TIFFs found for '{dataset}' in {res_dir}")

    for cell_file in cell_files:
        process_tile(gsm_dir, cell_file)

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract cell and nuclear boundaries from Mesmer segmentation masks using a TSV manifest.")
    parser.add_argument("--root_dir", type=Path, default=Path("."), help="Root directory used for relative manifest paths. Default: current directory.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing dataset and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index. Typically $LSB_JOBINDEX.")
    args = parser.parse_args()

    main(root_dir=args.root_dir, manifest_path=args.manifest, array_index=args.array_index)