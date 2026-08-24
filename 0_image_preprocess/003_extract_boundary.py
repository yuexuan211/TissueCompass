#!/usr/bin/env python

import os
import sys
import warnings
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile as tiff
from skimage.measure import find_contours

warnings.filterwarnings("default")

# =========================================================
# SETTINGS
# =========================================================
ROOT_DIR = Path("/path/to/your/data")
N_JOBS = 50

# =========================================================
# EXTRACT BOUNDARIES
# =========================================================


def extract_boundaries_dict(seg):

    boundary_dict = {}

    labels = np.unique(seg)
    labels = labels[labels != 0]

    for lab in labels:

        contours = find_contours(
            seg == lab,
            0.5,
        )

        if len(contours) == 0:
            warnings.warn(f"No contour found for label {lab}")
            continue

        c = max(contours, key=len)

        # find_contours returns (row, col) = (y, x)
        boundary = [(float(x), float(y)) for y, x in c]

        boundary_dict[int(lab)] = boundary

    return boundary_dict


# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_tile(gsm_dir, cell_file):

    res_dir = gsm_dir / "mesmer_results"

    prefix = cell_file.name.replace(
        "_cells.tif",
        "",
    )

    cell_path = res_dir / cell_file.name
    nucleus_path = res_dir / f"{prefix}_nuclei.tif"
    cell_boundary_path = res_dir / f"{prefix}_cell_boundaries.parquet"
    nucleus_boundary_path = res_dir / f"{prefix}_nucleus_boundaries.parquet"

    # -----------------------------------------------------
    # CHECK INPUTS
    # -----------------------------------------------------

    if not cell_path.exists():
        warnings.warn(f"Missing cell segmentation: {cell_path}")
        return

    if not nucleus_path.exists():
        warnings.warn(f"Missing nucleus segmentation: {nucleus_path}")
        return

    # -----------------------------------------------------
    # SKIP ONLY IF BOTH OUTPUTS EXIST
    # -----------------------------------------------------

    if cell_boundary_path.exists() and nucleus_boundary_path.exists():
        print(
            "  [SKIP] boundaries already exist",
            flush=True,
        )
        return

    try:

        seg_cells = tiff.imread(cell_path)
        seg_nuclei = tiff.imread(nucleus_path)
        cell_boundaries = extract_boundaries_dict(seg_cells)
        nucleus_boundaries = extract_boundaries_dict(seg_nuclei)

        cell_df = pd.DataFrame(
            [
                {
                    "cell_id": cell_id,
                    "cell_boundary": boundary,
                }
                for cell_id, boundary in cell_boundaries.items()
            ]
        )

        cell_df.to_parquet(
            cell_boundary_path,
            index=False,
        )

        nucleus_df = pd.DataFrame(
            [
                {
                    "nucleus_id": nucleus_id,
                    "nucleus_boundary": boundary,
                }
                for nucleus_id, boundary in nucleus_boundaries.items()
            ]
        )

        nucleus_df.to_parquet(
            nucleus_boundary_path,
            index=False,
        )

    except Exception:
        print(
            f"[ERROR] {gsm_dir.name}/{prefix}",
            flush=True,
        )
        traceback.print_exc()


# =========================================================
# MAIN
# =========================================================


def main():

    gsm_dirs = sorted(
        d for d in ROOT_DIR.iterdir() if d.is_dir() and d.name.startswith("GSM")
    )

    if len(gsm_dirs) == 0:
        print(
            "[ERROR] No GSM folders found",
            flush=True,
        )
        sys.exit(1)

    # -----------------------------------------------------
    # JOB INDEX
    # -----------------------------------------------------

    if "LSB_JOBINDEX" in os.environ:
        job_idx = int(os.environ["LSB_JOBINDEX"]) - 1
    elif len(sys.argv) >= 2:
        job_idx = int(sys.argv[1]) - 1
    else:
        raise ValueError("No job index. Use LSB_JOBINDEX or provide an index.")

    # -----------------------------------------------------
    # MAP JOB → GSM
    # -----------------------------------------------------

    if job_idx < 0 or job_idx >= len(gsm_dirs):
        print(
            f"[EXIT] Job {job_idx + 1} " f"has no corresponding GSM",
            flush=True,
        )
        return

    gsm_dir = gsm_dirs[job_idx]

    # -----------------------------------------------------
    # MESMER DIRECTORY
    # -----------------------------------------------------

    res_dir = gsm_dir / "mesmer_results"

    if not res_dir.exists():
        print(
            f"[ERROR] mesmer_results not found: {res_dir}",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # CELL FILES
    # -----------------------------------------------------

    cell_files = sorted(res_dir.glob("*_cells.tif"))

    if len(cell_files) == 0:
        print(
            "[WARNING] No cell segmentation TIFFs found",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # PROCESS
    # -----------------------------------------------------

    for cell_file in cell_files:
        process_tile(
            gsm_dir,
            cell_file,
        )

    print(
        f"\n[DONE] {gsm_dir.name}",
        flush=True,
    )


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
