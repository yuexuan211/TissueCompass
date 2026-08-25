#!/usr/bin/env python

import argparse
import warnings
import traceback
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
        contours = find_contours(
            seg == lab,
            0.5,
        )

        if len(contours) == 0:
            warnings.warn(f"No contour found for label {lab}")
            continue

        c = max(
            contours,
            key=len,
        )

        boundary = [(float(x), float(y)) for y, x in c]

        boundary_dict[int(lab)] = boundary

    return boundary_dict


# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_tile(
    gsm_dir,
    cell_file,
):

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
    # SKIP IF BOTH OUTPUTS EXIST
    # -----------------------------------------------------
    if cell_boundary_path.exists() and nucleus_boundary_path.exists():

        print(
            f"  [SKIP] boundaries already exist: " f"{prefix}",
            flush=True,
        )

        return

    try:

        # -------------------------------------------------
        # LOAD SEGMENTATION MASKS
        # -------------------------------------------------
        seg_cells = tiff.imread(cell_path)
        seg_nuclei = tiff.imread(nucleus_path)

        # -------------------------------------------------
        # EXTRACT BOUNDARIES
        # -------------------------------------------------
        cell_boundaries = extract_boundaries_dict(seg_cells)
        nucleus_boundaries = extract_boundaries_dict(seg_nuclei)

        # -------------------------------------------------
        # CELL BOUNDARIES
        # -------------------------------------------------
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

        # -------------------------------------------------
        # NUCLEUS BOUNDARIES
        # -------------------------------------------------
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
            f"[ERROR] " f"{gsm_dir.name}/{prefix}",
            flush=True,
        )
        traceback.print_exc()


# =========================================================
# MAIN
# =========================================================
def main(
    root_dir,
    array_index,
    n_jobs,
):

    root_dir = Path(root_dir)

    # -----------------------------------------------------
    # CHECK ARRAY INDEX
    # -----------------------------------------------------
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    job_idx = array_index - 1

    # -----------------------------------------------------
    # FIND GSM DIRECTORIES
    # -----------------------------------------------------
    gsm_dirs = sorted(
        [d for d in root_dir.iterdir() if d.is_dir() and d.name.startswith("GSM")]
    )

    if len(gsm_dirs) == 0:
        print(
            "[ERROR] No GSM folders found",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # MAP JOB → GSM
    # -----------------------------------------------------
    if job_idx >= len(gsm_dirs):
        print(
            f"[EXIT] Job {array_index} has no " f"corresponding GSM.",
            flush=True,
        )
        print(
            f"Expected array indices: " f"1-{len(gsm_dirs)}",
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
            f"[ERROR] mesmer_results not found: " f"{res_dir}",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # CELL FILES
    # -----------------------------------------------------
    cell_files = sorted(res_dir.glob("*_cells.tif"))

    if len(cell_files) == 0:
        print(
            "[WARNING] No cell segmentation " "TIFFs found",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # PROCESS ALL TILES
    # -----------------------------------------------------
    for i, cell_file in enumerate(
        cell_files,
        start=1,
    ):
        process_tile(
            gsm_dir,
            cell_file,
        )


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Extract cell and nuclear boundaries " "from Mesmer segmentation masks."
        )
    )

    parser.add_argument(
        "--root_dir",
        required=True,
        help=("Root directory containing GSM folders."),
    )

    parser.add_argument(
        "--array_index",
        type=int,
        required=True,
        help=("1-based LSF array index. " "Typically $LSB_JOBINDEX."),
    )

    parser.add_argument(
        "--n_jobs",
        type=int,
        default=50,
        help=("Total number of LSF array jobs. " "Default: 50."),
    )

    args = parser.parse_args()

    main(
        root_dir=args.root_dir,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
    )
