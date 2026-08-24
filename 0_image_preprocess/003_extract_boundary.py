#!/usr/bin/env python
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from skimage.measure import find_contours
import tifffile as tiff
warnings.filterwarnings("ignore", category=UserWarning)
# =========================================================
# SETTINGS
# =========================================================

ROOT_DIR = "."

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

            continue

        c = max(
            contours,
            key=len,
        )

        boundary = [(float(x), float(y)) for y, x in c]

        boundary_dict[int(lab)] = boundary

    return boundary_dict


# =========================================================
# COLLECT ALL TILES
# =========================================================
def collect_tiles():

    all_tiles = []

    for gsm in os.listdir(ROOT_DIR):

        gsm_path = os.path.join(
            ROOT_DIR,
            gsm,
        )

        if not gsm.startswith("GSM"):

            continue

        if not os.path.isdir(gsm_path):

            continue

        res_dir = os.path.join(
            gsm_path,
            "mesmer_results",
        )

        if not os.path.isdir(res_dir):

            continue

        # -------------------------------------------------
        # Find cell segmentation files
        # -------------------------------------------------

        for fname in os.listdir(res_dir):

            if fname.endswith("_cells.tif"):

                all_tiles.append(
                    (
                        gsm,
                        fname,
                    )
                )

    return sorted(all_tiles)


# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_tile(
    gsm,
    cell_file,
):

    res_dir = Path(gsm) / "mesmer_results"

    # -----------------------------------------------------
    # Determine prefix
    # -----------------------------------------------------

    prefix = cell_file.replace(
        "_cells.tif",
        "",
    )

    # -----------------------------------------------------
    # Input files
    # -----------------------------------------------------

    cell_path = res_dir / cell_file

    nucleus_path = res_dir / f"{prefix}_nuclei.tif"

    # -----------------------------------------------------
    # Output files
    # -----------------------------------------------------

    cell_boundary_path = res_dir / f"{prefix}_cell_boundaries.parquet"

    nucleus_boundary_path = res_dir / f"{prefix}_nucleus_boundaries.parquet"

    # =====================================================
    # CHECK EXISTING RESULTS
    # =====================================================

    if cell_boundary_path.exists() and nucleus_boundary_path.exists():

        print("[SKIP] boundaries already exist")

        return

    # =====================================================
    # CHECK INPUT FILES
    # =====================================================

    if not cell_path.exists():

        print(f"[ERROR] Missing cell segmentation:\n" f"{cell_path}")

        return

    if not nucleus_path.exists():

        print(f"[ERROR] Missing nucleus segmentation:\n" f"{nucleus_path}")

        return

    # =====================================================
    # PROCESS
    # =====================================================

    try:

        seg_cells = tiff.imread(cell_path)

        seg_nuc = tiff.imread(nucleus_path)

        cell_boundaries = extract_boundaries_dict(seg_cells)

        cell_records = []

        for cell_id, boundary in cell_boundaries.items():

            cell_records.append(
                {
                    "cell_id": cell_id,
                    "cell_boundary": boundary,
                }
            )

        cell_df = pd.DataFrame(cell_records)

        nucleus_boundaries = extract_boundaries_dict(seg_nuc)

        nucleus_records = []

        for nucleus_id, boundary in nucleus_boundaries.items():

            nucleus_records.append(
                {
                    "nucleus_id": nucleus_id,
                    "nucleus_boundary": boundary,
                }
            )

        nucleus_df = pd.DataFrame(nucleus_records)

        cell_df.to_parquet(
            cell_boundary_path,
            index=False,
        )

        nucleus_df.to_parquet(
            nucleus_boundary_path,
            index=False,
        )

    except Exception as e:

        import traceback

        print(f"[ERROR] " f"{gsm}/{prefix}")

        traceback.print_exc()


# =========================================================
# MAIN
# =========================================================
def main():

    # =====================================================
    # CHECK ARRAY INDEX
    # =====================================================

    if len(sys.argv) < 2:

        print("Missing array index")

        print("Usage: python script.py <array_index>")

        sys.exit(1)

    job_idx = int(sys.argv[1]) - 1

    # =====================================================
    # COLLECT FILES
    # =====================================================

    all_tiles = collect_tiles()

    if len(all_tiles) == 0:

        print("No segmentation files found")

        sys.exit(0)

    print(f"Total tiles: " f"{len(all_tiles)}")

    # =====================================================
    # JOB SPLITTING
    # =====================================================

    tiles = all_tiles[job_idx::N_JOBS]

    if len(tiles) == 0:

        print(f"[EXIT] No tiles for " f"job {job_idx + 1}")

        sys.exit(0)

    print(f"[JOB {job_idx + 1}] " f"Processing {len(tiles)} tiles")

    # =====================================================
    # PROCESS TILES
    # =====================================================

    for gsm, fname in tiles:

        process_tile(
            gsm,
            fname,
        )

    # =====================================================
    # DONE
    # =====================================================

    print(f"[JOB {job_idx + 1}] JOB DONE")


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":

    main()
