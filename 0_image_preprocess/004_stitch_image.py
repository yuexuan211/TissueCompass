#!/usr/bin/env python
import argparse
import os
import re
import traceback
import warnings
from pathlib import Path
import pandas as pd
import numpy as np

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# =========================================================
# PARSE XY FROM FILENAME
# =========================================================
def parse_coords(
    fov_name,
):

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
    tile_size,
    margin,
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

        bfile = (
            res_dir
            / f"{prefix}_cell_boundaries.parquet"
        )

        if not bfile.exists():
            print(
                f"[SKIP CELL] Missing boundary: "
                f"{bfile.name}",
                flush=True,
            )
            continue

        try:
            cdf = pd.read_parquet(
                cfile
            )
            bdf = pd.read_parquet(
                bfile
            )

            cdf["fov"] = prefix
            bdf["fov"] = prefix

            centroid_list.append(
                cdf
            )
            boundary_list.append(
                bdf
            )

        except Exception as e:
            print(
                f"[ERROR CELL LOAD] "
                f"{prefix}: {e}",
                flush=True,
            )

    # =====================================================
    # CHECK DATA
    # =====================================================
    if len(centroid_list) == 0:
        print(
            "[WARNING] No valid cell tiles",
            flush=True,
        )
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
    cells["cell_id"] = (
        cells["cell_id"]
        .astype(int)
    )

    cell_boundaries["cell_id"] = (
        cell_boundaries["cell_id"]
        .astype(int)
    )

    cells["cell_uid"] = (
        cells["fov"]
        + "_"
        + cells["cell_id"].astype(str)
    )

    cell_boundaries["cell_uid"] = (
        cell_boundaries["fov"]
        + "_"
        + cell_boundaries["cell_id"].astype(str)
    )

    # =====================================================
    # MERGE CELL FEATURES + BOUNDARY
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

    cells = cells[
        cells["cell_boundary"].notna()
    ].copy()

    after = len(cells)

    if len(cells) == 0:
        print(
            "[WARNING] No cells with valid boundaries",
            flush=True,
        )
        return None

    # =====================================================
    # GLOBAL COORDINATES
    # =====================================================
    coords = cells["fov"].apply(
        parse_coords
    )

    cells["x_offset"] = [
        c[0] for c in coords
    ]

    cells["y_offset"] = [
        c[1] for c in coords
    ]

    cells["global_x"] = (
        cells["cell_centroid_x"]
        + cells["x_offset"]
    )

    cells["global_y"] = (
        cells["cell_centroid_y"]
        + cells["y_offset"]
    )

    # =====================================================
    # SHIFT CELL BOUNDARIES
    # =====================================================
    cells["cell_boundary_global"] = (
        cells.apply(
            lambda r: shift_boundary(
                r["cell_boundary"],
                r["x_offset"],
                r["y_offset"],
            ),
            axis=1,
        )
    )

    # =====================================================
    # EDGE CUT
    # =====================================================

    x = cells[
        "cell_centroid_x"
    ]
    y = cells[
        "cell_centroid_y"
    ]

    keep = (
        (x > left)
        & (x < right)
        & (y > top)
        & (y < bottom)
    )

    before_cut = len(cells)

    cells = cells[
        keep
    ].copy()

    after_cut = len(cells)

    # =====================================================
    # CLEAN FOV NAME
    # =====================================================
    cells["fov"] = cells[
        "fov"
    ].str.replace(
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
    tile_size,
    margin,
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

        bfile = (
            res_dir
            / f"{prefix}_nucleus_boundaries.parquet"
        )

        if not bfile.exists():
            print(
                f"[SKIP NUCLEUS] Missing boundary: "
                f"{bfile.name}",
                flush=True,
            )
            continue

        try:
            ndf = pd.read_parquet(
                nfile
            )
            bdf = pd.read_parquet(
                bfile
            )

            ndf["fov"] = prefix
            bdf["fov"] = prefix

            centroid_list.append(
                ndf
            )

            boundary_list.append(
                bdf
            )

        except Exception as e:
            print(
                f"[ERROR NUCLEUS LOAD] "
                f"{prefix}: {e}",
                flush=True,
            )

    # =====================================================
    # CHECK DATA
    # =====================================================
    if len(centroid_list) == 0:
        print(
            "[WARNING] No valid nucleus tiles",
            flush=True,
        )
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
    nuclei["nucleus_id"] = (
        nuclei["nucleus_id"]
        .astype(int)
    )

    nucleus_boundaries[
        "nucleus_id"
    ] = (
        nucleus_boundaries[
            "nucleus_id"
        ].astype(int)
    )

    nuclei["nucleus_uid"] = (
        nuclei["fov"]
        + "_"
        + nuclei["nucleus_id"].astype(str)
    )

    nucleus_boundaries[
        "nucleus_uid"
    ] = (
        nucleus_boundaries["fov"]
        + "_"
        + nucleus_boundaries[
            "nucleus_id"
        ].astype(str)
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
    nuclei = nuclei[
        nuclei["nucleus_boundary"].notna()
    ].copy()
    after = len(nuclei)
    
    if len(nuclei) == 0:
        print(
            "[WARNING] No nuclei with valid boundaries",
            flush=True,
        )
        return None

    # =====================================================
    # GLOBAL COORDINATES
    # =====================================================
    coords = nuclei["fov"].apply(
        parse_coords
    )

    nuclei["x_offset"] = [
        c[0] for c in coords
    ]

    nuclei["y_offset"] = [
        c[1] for c in coords
    ]

    nuclei["global_x"] = (
        nuclei["centroid_x"]
        + nuclei["x_offset"]
    )

    nuclei["global_y"] = (
        nuclei["centroid_y"]
        + nuclei["y_offset"]
    )

    # =====================================================
    # SHIFT NUCLEUS BOUNDARIES
    # =====================================================
    nuclei["nucleus_boundary_global"] = (
        nuclei.apply(
            lambda r: shift_boundary(
                r["nucleus_boundary"],
                r["x_offset"],
                r["y_offset"],
            ),
            axis=1,
        )
    )

    # =====================================================
    # EDGE CUT
    # =====================================================
    x = nuclei[
        "centroid_x"
    ]
    y = nuclei[
        "centroid_y"
    ]

    keep = (
        (x > left)
        & (x < right)
        & (y > top)
        & (y < bottom)
    )

    before_cut = len(nuclei)
    nuclei = nuclei[
        keep
    ].copy()

    after_cut = len(nuclei)

    # =====================================================
    # CLEAN FOV NAME
    # =====================================================
    nuclei["fov"] = nuclei[
        "fov"
    ].str.replace(
        "^boost_dapi_",
        "",
        regex=True,
    )

    return nuclei


# =========================================================
# PROCESS ONE GSM
# =========================================================
def process_gsm(
    gsm,
    tile_size,
    overlap,
):

    gsm = Path(gsm)

    res_dir = (
        gsm / "mesmer_results"
    )
    cell_out_path = (
        gsm / "stitched_cells.parquet"
    )
    nucleus_out_path = (
        gsm / "stitched_nuclei.parquet"
    )

    # -----------------------------------------------------
    # CALCULATE MARGIN
    # -----------------------------------------------------
    margin = overlap // 2

    # =====================================================
    # CHECK MESMER DIRECTORY
    # =====================================================
    if not res_dir.exists():
        print(
            f"[ERROR] mesmer_results not found: "
            f"{res_dir}",
            flush=True,
        )
        return

    # =====================================================
    # CHECK IF BOTH ALREADY EXIST
    # =====================================================
    if (
        cell_out_path.exists()
        and nucleus_out_path.exists()
    ):

        print(
            "[SKIP] Already stitched",
            flush=True,
        )

        return

    # =====================================================
    # COLLECT CELL FILES
    # =====================================================
    cell_files = sorted(
        res_dir.glob(
            "*_cells.parquet"
        )
    )

    # =====================================================
    # COLLECT NUCLEUS FILES
    # =====================================================
    nucleus_files = sorted(
        res_dir.glob(
            "*_nuclei.parquet"
        )
    )

    # =====================================================
    # STITCH CELLS
    # =====================================================
    cells = None

    if len(cell_files) > 0:
        cells = stitch_cells(
            res_dir,
            cell_files,
            tile_size,
            margin,
        )

    else:
        print(
            "[WARNING] No cell files found",
            flush=True,
        )

    # =====================================================
    # STITCH NUCLEI
    # =====================================================
    nuclei = None

    if len(nucleus_files) > 0:
        nuclei = stitch_nuclei(
            res_dir,
            nucleus_files,
            tile_size,
            margin,
        )

    else:
        print(
            "[WARNING] No nucleus files found",
            flush=True,
        )

    # =====================================================
    # SAVE CELLS
    # =====================================================
    if cells is not None:
        cells.to_parquet(
            cell_out_path,
            index=False,
        )

    # =====================================================
    # SAVE NUCLEI
    # =====================================================
    if nuclei is not None:
        nuclei.to_parquet(
            nucleus_out_path,
            index=False,
        )


    # =====================================================
    # SUMMARY
    # =====================================================
    n_cells = (
        len(cells)
        if cells is not None
        else 0
    )

    n_nuclei = (
        len(nuclei)
        if nuclei is not None
        else 0
    )


# =========================================================
# MAIN
# =========================================================
def main(
    root_dir,
    array_index,
    tile_size,
    overlap,
):

    root_dir = Path(
        root_dir
    )

    if not root_dir.exists():
        raise FileNotFoundError(
            f"Root directory does not exist: "
            f"{root_dir}"
        )

 
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    job_idx = (
        array_index - 1
    )

    # =====================================================
    # FIND GSM DIRECTORIES
    # =====================================================
    gsms = sorted(
        [
            d
            for d in root_dir.iterdir()
            if (
                d.is_dir()
                and d.name.startswith("GSM")
            )
        ]
    )

    if len(gsms) == 0:
        return

    # =====================================================
    # CHECK JOB RANGE
    # =====================================================
    if job_idx >= len(gsms):
        print(
            f"[EXIT] Job {array_index} "
            f"has no corresponding GSM.",
            flush=True,
        )
        print(
            f"Valid array indices: "
            f"1-{len(gsms)}",
            flush=True,
        )

        return

    # =====================================================
    # SELECT GSM
    # =====================================================
    gsm = gsms[job_idx]

    # =====================================================
    # PROCESS GSM
    # =====================================================
    try:
        process_gsm(
            gsm,
            tile_size,
            overlap,
        )

    except Exception:
        print(
            f"[ERROR] Failed processing "
            f"{gsm}",
            flush=True,
        )
        traceback.print_exc()
        raise


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Stitch Mesmer cell and nuclear "
            "segmentation results from overlapping tiles."
        )
    )

    parser.add_argument(
        "--root_dir",
        required=True,
        help=(
            "Root directory containing GSM folders."
        ),
    )

    parser.add_argument(
        "--array_index",
        type=int,
        required=True,
        help=(
            "1-based LSF array index. "
            "Typically $LSB_JOBINDEX."
        ),
    )

    parser.add_argument(
        "--tile_size",
        type=int,
        default=1024,
        help=(
            "Tile size in pixels. "
            "Default: 1024."
        ),
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help=(
            "Tile overlap in pixels. "
            "Default: 100."
        ),
    )

    args = parser.parse_args()

    main(
        root_dir=args.root_dir,
        array_index=args.array_index,
        tile_size=args.tile_size,
        overlap=args.overlap,
    )