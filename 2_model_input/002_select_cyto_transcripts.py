#!/usr/bin/env python
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon
import argparse

warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# PROCESS ONE GSM
# =========================================================

def process_gsm(
    gsm,
    root_dir,
    pixel_size,
):

    gsm_dir = root_dir / gsm
    cell_dir = gsm_dir / "mesmer_results"
    tx_file = gsm_dir / "filtered_math.parquet"

    cell_files = sorted(
        cell_dir.glob("*_cells.parquet")
    )
    nucleus_files = sorted(
        cell_dir.glob("*_nuclei.parquet")
    )

    if len(cell_files) == 0:
        raise FileNotFoundError(
            f"No *_cells.parquet files found in {cell_dir}"
        )

    if len(nucleus_files) == 0:
        raise FileNotFoundError(
            f"No *_nuclei.parquet files found in {cell_dir}"
        )

    if not tx_file.exists():
        raise FileNotFoundError(
            f"Missing transcript file: {tx_file}"
        )

    # =====================================================
    # LOAD CELL DATA
    # =====================================================

    cell_list = []

    for file in cell_files:

        df = pd.read_parquet(file)

        if df.empty:
            continue

        if "fov" not in df.columns:
            df["fov"] = file.stem.replace(
                "_cells",
                "",
            )

        cell_list.append(df)

    if len(cell_list) == 0:
        raise ValueError(
            "All cell parquet files are empty"
        )

    cells = pd.concat(
        cell_list,
        ignore_index=True,
    )

    # =====================================================
    # LOAD NUCLEUS DATA
    # =====================================================

    nucleus_list = []

    for file in nucleus_files:

        df = pd.read_parquet(file)

        if df.empty:
            continue

        if "fov" not in df.columns:
            df["fov"] = file.stem.replace(
                "_nuclei",
                "",
            )

        nucleus_list.append(df)

    if len(nucleus_list) == 0:
        raise ValueError(
            "All nucleus parquet files are empty"
        )

    nuclei = pd.concat(
        nucleus_list,
        ignore_index=True,
    )

    # =====================================================
    # LOAD TRANSCRIPTS
    # =====================================================

    tx = pd.read_parquet(tx_file)

    required_tx = [
        "x_location",
        "y_location",
        "feature_name",
    ]

    required_cells = [
        "cell_uid",
        "cell_boundary_global",
    ]

    required_nuclei = [
        "nucleus_id",
        "nucleus_boundary_global",
    ]

    for col in required_tx:

        if col not in tx.columns:
            raise ValueError(
                f"Transcript column missing: {col}"
            )

    for col in required_cells:

        if col not in cells.columns:
            raise ValueError(
                f"Cell column missing: {col}"
            )

    for col in required_nuclei:

        if col not in nuclei.columns:
            raise ValueError(
                f"Nucleus column missing: {col}"
            )

    # =====================================================
    # SCALE TRANSCRIPTS
    # =====================================================

    tx["x"] = (
        tx["x_location"] /
        pixel_size
    )

    tx["y"] = (
        tx["y_location"] /
        pixel_size
    )

    # =====================================================
    # BUILD POLYGON FUNCTION
    # =====================================================

    def make_polygon(coords):

        try:

            if coords is None:
                return None

            if len(coords) < 3:
                return None

            polygon = Polygon(coords)

            if polygon.is_empty:
                return None

            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            if polygon.is_empty:
                return None

            return polygon

        except Exception:
            return None

    # =====================================================
    # BUILD CELL POLYGONS
    # =====================================================

    cells["cell_poly"] = (
        cells["cell_boundary_global"]
        .apply(make_polygon)
    )

    cells = cells[
        cells["cell_poly"].notna()
    ].copy()

    if len(cells) == 0:
        raise ValueError(
            "No valid cell polygons"
        )

    # =====================================================
    # BUILD NUCLEUS POLYGONS
    # =====================================================

    nuclei["nuc_poly"] = (
        nuclei["nucleus_boundary_global"]
        .apply(make_polygon)
    )

    nuclei = nuclei[
        nuclei["nuc_poly"].notna()
    ].copy()

    if len(nuclei) == 0:
        raise ValueError(
            "No valid nucleus polygons"
        )

    # =====================================================
    # BUILD TRANSCRIPT GEODATAFRAME
    # =====================================================

    gdf_tx = gpd.GeoDataFrame(
        tx,
        geometry=gpd.points_from_xy(
            tx["x"],
            tx["y"],
        ),
        crs=None,
    )

    # =====================================================
    # BUILD CELL GEODATAFRAME
    # =====================================================

    gdf_cells = gpd.GeoDataFrame(
        cells[
            [
                "cell_uid",
                "cell_poly",
            ]
        ],
        geometry="cell_poly",
        crs=None,
    )

    # =====================================================
    # BUILD NUCLEUS GEODATAFRAME
    # =====================================================

    gdf_nuclei = gpd.GeoDataFrame(
        nuclei[
            [
                "nucleus_id",
                "nuc_poly",
            ]
        ],
        geometry="nuc_poly",
        crs=None,
    )

    # =====================================================
    # CELL SPATIAL JOIN
    # =====================================================

    tx_in_cell = gpd.sjoin(
        gdf_tx,
        gdf_cells,
        how="left",
        predicate="within",
    )

    # =====================================================
    # NUCLEUS SPATIAL JOIN
    # =====================================================

    tx_in_nucleus = gpd.sjoin(
        gdf_tx,
        gdf_nuclei,
        how="left",
        predicate="within",
    )

    # =====================================================
    # HANDLE DUPLICATE CELL MATCHES
    # =====================================================

    tx_in_cell_unique = (
        tx_in_cell[
            ~tx_in_cell.index.duplicated(
                keep="first"
            )
        ]
    )

    # =====================================================
    # HANDLE DUPLICATE NUCLEUS MATCHES
    # =====================================================

    tx_in_nucleus_unique = (
        tx_in_nucleus[
            ~tx_in_nucleus.index.duplicated(
                keep="first"
            )
        ]
    )

    # =====================================================
    # ASSIGN CELL UID
    # =====================================================

    gdf_tx["cell_uid"] = pd.NA

    cell_valid = (
        tx_in_cell_unique["cell_uid"].notna()
    )

    gdf_tx.loc[
        cell_valid.index[cell_valid],
        "cell_uid",
    ] = (
        tx_in_cell_unique.loc[
            cell_valid,
            "cell_uid",
        ].values
    )

    # =====================================================
    # ASSIGN NUCLEUS ID
    # =====================================================

    gdf_tx["nucleus_id"] = pd.NA

    nucleus_valid = (
        tx_in_nucleus_unique[
            "nucleus_id"
        ].notna()
    )

    gdf_tx.loc[
        nucleus_valid.index[nucleus_valid],
        "nucleus_id",
    ] = (
        tx_in_nucleus_unique.loc[
            nucleus_valid,
            "nucleus_id",
        ].values
    )

    # =====================================================
    # COMPARTMENT ASSIGNMENT
    # =====================================================

    gdf_tx["compartment"] = "outside"

    # -----------------------------------------------------
    # Inside a cell
    # -----------------------------------------------------

    cell_idx = (
        gdf_tx["cell_uid"].notna()
    )

    gdf_tx.loc[
        cell_idx,
        "compartment",
    ] = "cytoplasm"

    # -----------------------------------------------------
    # Inside a nucleus
    # -----------------------------------------------------

    nucleus_idx = (
        gdf_tx["nucleus_id"].notna()
    )

    gdf_tx.loc[
        nucleus_idx,
        "compartment",
    ] = "nucleus"

    # =====================================================
    # FILTER CYTOPLASM
    # =====================================================

    cyto = gdf_tx[
        gdf_tx["compartment"] == "cytoplasm"
    ].copy()

    # =====================================================
    # CELL METADATA
    # =====================================================

    metadata_columns = [
        "cell_uid",
        "global_x",
        "global_y",
        "fov",
        "cell_area",
        "eccentricity",
        "major_minor_axis_ratio",
        "perimeter",
        "cell_boundary_global",
    ]

    metadata_columns = [
        col
        for col in metadata_columns
        if col in cells.columns
    ]

    cell_meta = (
        cells[metadata_columns]
        .drop_duplicates("cell_uid")
    )

    # =====================================================
    # MERGE CELL METADATA
    # =====================================================

    final = cyto.merge(
        cell_meta,
        on="cell_uid",
        how="left",
    )

    # =====================================================
    # FINAL COLUMNS
    # =====================================================

    output_columns = [
        "feature_name",
        "x",
        "y",
        "cell_uid",
        "global_x",
        "global_y",
        "fov",
        "cell_area",
        "eccentricity",
        "major_minor_axis_ratio",
        "perimeter",
        "cell_boundary_global",
    ]

    output_columns = [
        col
        for col in output_columns
        if col in final.columns
    ]

    final = final[
        output_columns
    ].rename(
        columns={
            "x": "x_location",
            "y": "y_location",
        }
    )

    output_file = (
        gsm_dir /
        "math.parquet"
    )

    final.to_parquet(
        output_file,
        index=False,
    )

# =========================================================
# MAIN
# =========================================================

def main(
    root_dir,
    pixel_size,
    job_idx,
):

    gsm_list = sorted(
        [
            d.name
            for d in root_dir.iterdir()
            if (
                d.is_dir()
                and d.name.startswith("GSM")
            )
        ]
    )

    if len(gsm_list) == 0:
        raise ValueError(
            f"No GSM folders found in {root_dir}"
        )

    if job_idx < 1:
        raise ValueError(
            f"Invalid job index: {job_idx}"
        )

    if job_idx > len(gsm_list):
        raise IndexError(
            f"Job index {job_idx} exceeds "
            f"number of GSM folders "
            f"({len(gsm_list)})"
        )

    gsm = gsm_list[job_idx - 1]

    process_gsm(
        gsm=gsm,
        root_dir=root_dir,
        pixel_size=pixel_size,
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Assign filtered transcripts to segmented "
            "cells and nuclei using spatial polygons"
        )
    )

    parser.add_argument(
        "--root_dir",
        type=Path,
        required=True,
        help=(
            "Root directory containing GSM folders. "
            "Each GSM folder should contain "
            "filtered_math.parquet and mesmer_results/"
        ),
    )

    parser.add_argument(
        "--pixel_size",
        type=float,
        default=0.2125,
        help=(
            "Microns per pixel used to convert "
            "transcript coordinates to pixel coordinates"
        ),
    )

    parser.add_argument(
        "--job_idx",
        type=int,
        required=True,
        help=(
            "LSF array job index, usually "
            "$LSB_JOBINDEX"
        ),
    )

    args = parser.parse_args()

    main(
        root_dir=args.root_dir,
        pixel_size=args.pixel_size,
        job_idx=args.job_idx,
    )