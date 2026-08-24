#!/usr/bin/env python
import os
import sys
import re
import traceback
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# SETTINGS
# =========================================================
ROOT_DIR = "/path/to/your/data"
TILE_SIZE = 1024
OVERLAP = 100
MARGIN = OVERLAP // 2

# =========================================================
# PARSE XY FROM FILENAME
# =========================================================
def parse_coords(fov_name):

    m = re.search(
        r"y(\d+)_x(\d+)",
        fov_name,
    )

    if m is None:
        return 0, 0

    y = int(m.group(1))
    x = int(m.group(2))

    return x, y

# =========================================================
# SHIFT BOUNDARY
# =========================================================
def shift_boundary(
    coords,
    dx,
    dy,
):

    if coords is None:
        return None

    return [
        (
            x + dx,
            y + dy,
        )
        for x, y in coords
    ]

# =========================================================
# STITCH CELL DATA
# =========================================================
def stitch_cells(
    res_dir,
    cell_files,
):

    centroid_list = []
    boundary_list = []

    # =====================================================
    # LOAD CELL FILES
    # =====================================================
    for cfile in cell_files:

        prefix = cfile.name.replace(
            "_cells.parquet",
            "",
        )
        bfile = res_dir / f"{prefix}_cell_boundaries.parquet"

        if not bfile.exists():
            print(f"[SKIP CELL] " f"Missing boundary: " f"{bfile.name}")
            continue

        try:
            cdf = pd.read_parquet(cfile)
            bdf = pd.read_parquet(bfile)

            cdf["fov"] = prefix
            bdf["fov"] = prefix

            centroid_list.append(cdf)
            boundary_list.append(bdf)

        except Exception as e:
            print(f"[ERROR CELL LOAD] " f"{prefix}: {e}")

    if len(centroid_list) == 0:
        print("❌ No valid cell tiles")
        return None

    # =====================================================
    # CONCATENATE
    # =====================================================

    cells = pd.concat(
        centroid_list,
        ignore_index=True,
    )

    cell_boundaries = pd.concat(
        boundary_list,
        ignore_index=True,
    )

    # =====================================================
    # FIX COLUMN NAMES
    # =====================================================
    cells = cells.rename(
        columns={
            "centroid_x": "cell_centroid_x",
            "centroid_y": "cell_centroid_y",
        }
    )

    # =====================================================
    # CREATE UNIQUE CELL ID
    # =====================================================
    cells["cell_id"] = cells["cell_id"].astype(int)
    cell_boundaries["cell_id"] = cell_boundaries["cell_id"].astype(int)
    cells["cell_uid"] = cells["fov"] + "_" + cells["cell_id"].astype(str)
    cell_boundaries["cell_uid"] = (
        cell_boundaries["fov"] + "_" + cell_boundaries["cell_id"].astype(str)
    )

    # =====================================================
    # MERGE CELL FEATURES + CELL BOUNDARY
    # =====================================================
    cells = cells.merge(
        cell_boundaries[
            [
                "cell_uid",
                "cell_boundary",
            ]
        ],
        on="cell_uid",
        how="left",
    )

    # =====================================================
    # REMOVE CELLS WITHOUT BOUNDARY
    # =====================================================
    before = len(cells)
    cells = cells[cells["cell_boundary"].notna()].copy()
    after = len(cells)

    if len(cells) == 0:
        return None

    # =====================================================
    # GLOBAL COORDINATES
    # =====================================================
    coords = cells["fov"].apply(parse_coords)
    cells["x_offset"] = [c[0] for c in coords]
    cells["y_offset"] = [c[1] for c in coords]
    cells["global_x"] = cells["cell_centroid_x"] + cells["x_offset"]
    cells["global_y"] = cells["cell_centroid_y"] + cells["y_offset"]

    # =====================================================
    # SHIFT CELL BOUNDARIES
    # =====================================================

    cells["cell_boundary_global"] = cells.apply(
        lambda r: shift_boundary(
            r["cell_boundary"],
            r["x_offset"],
            r["y_offset"],
        ),
        axis=1,
    )

    # =====================================================
    # EDGE CUT
    # =====================================================

    LEFT = MARGIN
    RIGHT = TILE_SIZE - MARGIN
    TOP = MARGIN
    BOTTOM = TILE_SIZE - MARGIN

    x = cells["cell_centroid_x"]
    y = cells["cell_centroid_y"]

    keep = (x > LEFT) & (x < RIGHT) & (y > TOP) & (y < BOTTOM)

    before_cut = len(cells)
    cells = cells[keep].copy()
    after_cut = len(cells)

    # =====================================================
    # CLEAN FOV NAME
    # =====================================================

    cells["fov"] = cells["fov"].str.replace(
        "^boost_dapi_",
        "",
        regex=True,
    )

    return cells


# =========================================================
# STITCH NUCLEUS DATA
# =========================================================
def stitch_nuclei(
    res_dir,
    nucleus_files,
):

    centroid_list = []
    boundary_list = []

    # =====================================================
    # LOAD NUCLEUS FILES
    # =====================================================

    for nfile in nucleus_files:
        prefix = nfile.name.replace(
            "_nuclei.parquet",
            "",
        )

        bfile = res_dir / f"{prefix}_nucleus_boundaries.parquet"

        if not bfile.exists():
            print(f"[SKIP NUCLEUS] " f"Missing boundary: " f"{bfile.name}")
            continue

        try:

            ndf = pd.read_parquet(nfile)
            bdf = pd.read_parquet(bfile)

            ndf["fov"] = prefix
            bdf["fov"] = prefix

            centroid_list.append(ndf)
            boundary_list.append(bdf)

        except Exception as e:
            print(f"[ERROR NUCLEUS LOAD] " f"{prefix}: {e}")

    # =====================================================
    # CHECK DATA
    # =====================================================

    if len(centroid_list) == 0:
        return None

    # =====================================================
    # CONCATENATE
    # =====================================================
    nuclei = pd.concat(
        centroid_list,
        ignore_index=True,
    )

    nucleus_boundaries = pd.concat(
        boundary_list,
        ignore_index=True,
    )

    # =====================================================
    # CREATE UNIQUE NUCLEUS ID
    # =====================================================
    nuclei["nucleus_id"] = nuclei["nucleus_id"].astype(int)
    nucleus_boundaries["nucleus_id"] = nucleus_boundaries["nucleus_id"].astype(int)
    nuclei["nucleus_uid"] = nuclei["fov"] + "_" + nuclei["nucleus_id"].astype(str)
    nucleus_boundaries["nucleus_uid"] = (
        nucleus_boundaries["fov"] + "_" + nucleus_boundaries["nucleus_id"].astype(str)
    )

    # =====================================================
    # MERGE NUCLEUS FEATURES + BOUNDARY
    # =====================================================
    nuclei = nuclei.merge(
        nucleus_boundaries[
            [
                "nucleus_uid",
                "nucleus_boundary",
            ]
        ],
        on="nucleus_uid",
        how="left",
    )

    # =====================================================
    # REMOVE NUCLEI WITHOUT BOUNDARY
    # =====================================================
    before = len(nuclei)
    nuclei = nuclei[nuclei["nucleus_boundary"].notna()].copy()
    after = len(nuclei)

    if len(nuclei) == 0:
        print("❌ No valid nuclei")
        return None

    # =====================================================
    # GLOBAL COORDINATES
    # =====================================================
    coords = nuclei["fov"].apply(parse_coords)
    nuclei["x_offset"] = [c[0] for c in coords]
    nuclei["y_offset"] = [c[1] for c in coords]
    nuclei["global_x"] = nuclei["centroid_x"] + nuclei["x_offset"]
    nuclei["global_y"] = nuclei["centroid_y"] + nuclei["y_offset"]

    # =====================================================
    # SHIFT NUCLEUS BOUNDARIES
    # =====================================================
    nuclei["nucleus_boundary_global"] = nuclei.apply(
        lambda r: shift_boundary(
            r["nucleus_boundary"],
            r["x_offset"],
            r["y_offset"],
        ),
        axis=1,
    )

    # =====================================================
    # EDGE CUT
    # =====================================================
    LEFT = MARGIN
    RIGHT = TILE_SIZE - MARGIN
    TOP = MARGIN
    BOTTOM = TILE_SIZE - MARGIN

    x = nuclei["centroid_x"]
    y = nuclei["centroid_y"]

    keep = (x > LEFT) & (x < RIGHT) & (y > TOP) & (y < BOTTOM)

    before_cut = len(nuclei)
    nuclei = nuclei[keep].copy()
    after_cut = len(nuclei)

    # =====================================================
    # CLEAN FOV NAME
    # =====================================================
    nuclei["fov"] = nuclei["fov"].str.replace(
        "^boost_dapi_",
        "",
        regex=True,
    )

    return nuclei


# =========================================================
# PROCESS ONE GSM
# =========================================================
def process_gsm(gsm):

    res_dir = Path(gsm) / "mesmer_results"
    cell_out_path = Path(gsm) / "stitched_cells.parquet"
    nucleus_out_path = Path(gsm) / "stitched_nuclei.parquet"

    if not res_dir.exists():
        print("❌ mesmer_results not found")
        return

    # =====================================================
    # CHECK IF BOTH ALREADY EXIST
    # =====================================================

    if cell_out_path.exists() and nucleus_out_path.exists():
        print("⏭️ already stitched, skipping")
        return

    # =====================================================
    # COLLECT CELL FILES
    # =====================================================

    cell_files = sorted(res_dir.glob("*_cells.parquet"))
    nucleus_files = sorted(res_dir.glob("*_nuclei.parquet"))

    # =====================================================
    # STITCH CELLS
    # =====================================================

    cells = None

    if len(cell_files) > 0:
        cells = stitch_cells(
            res_dir,
            cell_files,
        )
    else:
        print("⚠️ No cell files found")

    # =====================================================
    # STITCH NUCLEI
    # =====================================================

    nuclei = None

    if len(nucleus_files) > 0:
        nuclei = stitch_nuclei(
            res_dir,
            nucleus_files,
        )
    else:
        print("⚠️ No nucleus files found")

    # =====================================================
    # SAVE CELLS
    # =====================================================

    if cells is not None:
        cells.to_parquet(
            cell_out_path,
            index=False,
        )
        print(f"✅ Saved cells: " f"{cell_out_path}")

    # =====================================================
    # SAVE NUCLEI
    # =====================================================

    if nuclei is not None:
        nuclei.to_parquet(
            nucleus_out_path,
            index=False,
        )
        print(f"✅ Saved nuclei: " f"{nucleus_out_path}")

    # =====================================================
    # SUMMARY
    # =====================================================
    n_cells = len(cells) if cells is not None else 0
    n_nuclei = len(nuclei) if nuclei is not None else 0


# =========================================================
# MAIN
# =========================================================
def main():

    gsms = sorted(
        [
            d
            for d in os.listdir(ROOT_DIR)
            if (
                d.startswith("GSM")
                and os.path.isdir(
                    os.path.join(
                        ROOT_DIR,
                        d,
                    )
                )
            )
        ]
    )

    if len(gsms) == 0:
        print("❌ No GSM folders found")
        return

    if len(sys.argv) < 2:
        print("❌ Missing job index argument")
        print("Usage: " "python stitch.py <job_index>")
        sys.exit(1)

    job_idx = int(sys.argv[1]) - 1

    # =====================================================
    # CHECK JOB RANGE
    # =====================================================
    if job_idx < 0:
        print("❌ Invalid job index")
        sys.exit(1)

    if job_idx >= len(gsms):
        print(f"[EXIT] No GSM for " f"job {job_idx + 1}")
        return

    gsm_name = gsms[job_idx]
    gsm = Path(ROOT_DIR) / gsm_name

    # =====================================================
    # PROCESS GSM
    # =====================================================
    try:
        process_gsm(gsm)

    except Exception:
        print(f"[ERROR] " f"Failed processing {gsm}")
        traceback.print_exc()


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
