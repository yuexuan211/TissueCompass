#!/usr/bin/env python

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

# =========================================================
# CREATE POLYGON
# =========================================================
def make_polygon(coords):
    if coords is None or len(coords) < 3:
        return None

    try:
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

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset_path, pixel_size):
    dataset_path = Path(dataset_path)

    cell_dir = dataset_path / "mesmer_results"
    tx_file = dataset_path / "filtered_transcripts.parquet"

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
    tx = pd.read_parquet(
        tx_file
    )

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

    if tx.empty:
        raise ValueError(
            f"Transcript file is empty: {tx_file}"
        )

    # =====================================================
    # SCALE TRANSCRIPTS
    # =====================================================
    tx["x"] = (
        tx["x_location"]
        / pixel_size
    )

    tx["y"] = (
        tx["y_location"]
        / pixel_size
    )

    if not np.isfinite(
        tx["x"]
    ).all():
        raise ValueError(
            f"Transcript x coordinates contain "
            f"NaN or Inf: {tx_file}"
        )

    if not np.isfinite(
        tx["y"]
    ).all():
        raise ValueError(
            f"Transcript y coordinates contain "
            f"NaN or Inf: {tx_file}"
        )

    # Keep original transcript index for joins.
    tx = tx.reset_index(
        drop=True
    )

    tx["tx_index"] = tx.index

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
    # BUILD GEODATAFRAMES
    # =====================================================
    gdf_tx = gpd.GeoDataFrame(
        tx,
        geometry=gpd.points_from_xy(
            tx["x"],
            tx["y"],
        ),
        crs=None,
    )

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

    # One transcript should receive at most one cell.
    tx_in_cell = (
        tx_in_cell
        .reset_index()
        .rename(columns={"index": "tx_index_join"})
    )

    tx_in_cell = (
        tx_in_cell
        .drop_duplicates(
            subset="tx_index_join",
            keep="first",
        )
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

    tx_in_nucleus = (
        tx_in_nucleus
        .reset_index()
        .rename(columns={"index": "tx_index_join"})
    )

    tx_in_nucleus = (
        tx_in_nucleus
        .drop_duplicates(
            subset="tx_index_join",
            keep="first",
        )
    )

    # =====================================================
    # ASSIGN CELL UID
    # =====================================================
    gdf_tx["cell_uid"] = pd.NA

    cell_valid = (
        tx_in_cell["cell_uid"].notna()
    )

    cell_indices = tx_in_cell.loc[
        cell_valid,
        "tx_index_join",
    ].to_numpy()

    cell_values = tx_in_cell.loc[
        cell_valid,
        "cell_uid",
    ].to_numpy()

    gdf_tx.loc[
        cell_indices,
        "cell_uid",
    ] = cell_values

    # =====================================================
    # ASSIGN NUCLEUS ID
    # =====================================================
    gdf_tx["nucleus_id"] = pd.NA

    nucleus_valid = (
        tx_in_nucleus["nucleus_id"].notna()
    )

    nucleus_indices = tx_in_nucleus.loc[
        nucleus_valid,
        "tx_index_join",
    ].to_numpy()

    nucleus_values = tx_in_nucleus.loc[
        nucleus_valid,
        "nucleus_id",
    ].to_numpy()

    gdf_tx.loc[
        nucleus_indices,
        "nucleus_id",
    ] = nucleus_values

    # =====================================================
    # COMPARTMENT ASSIGNMENT
    # =====================================================
    gdf_tx["compartment"] = "outside"

    gdf_tx.loc[
        gdf_tx["cell_uid"].notna(),
        "compartment",
    ] = "cytoplasm"

    gdf_tx.loc[
        gdf_tx["nucleus_id"].notna(),
        "compartment",
    ] = "nucleus"

    # =====================================================
    # FILTER CYTOPLASM
    # =====================================================
    cyto = gdf_tx[
        gdf_tx["compartment"] == "cytoplasm"
    ].copy()

    if cyto.empty:
        raise RuntimeError(
            f"No cytoplasmic transcripts found in "
            f"{dataset_path}"
        )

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
        cells[
            metadata_columns
        ]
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

    if final.empty:
        raise RuntimeError(
            f"No cytoplasmic transcripts remain "
            f"for {dataset_path}"
        )

    # =====================================================
    # SAVE OUTPUT
    # =====================================================
    output_file = (
        dataset_path / "math.parquet"
    )

    final.to_parquet(
        output_file,
        index=False,
    )

    if not output_file.exists():
        raise RuntimeError(
            f"Output was not created: {output_file}"
        )

# =========================================================
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path,
        sep="\t",
    )

    required_columns = {
        "sample_id",
        "path",
    }

    missing = (
        required_columns
        - set(manifest.columns)
    )

    if missing:
        raise ValueError(
            f"Manifest missing required columns: "
            f"{sorted(missing)}"
        )

    manifest = manifest[
        ["sample_id", "path"]
    ].copy()

    manifest["sample_id"] = (
        manifest["sample_id"]
        .astype(str)
        .str.strip()
    )

    manifest["path"] = (
        manifest["path"]
        .astype(str)
        .str.strip()
    )

    manifest = manifest[
        (manifest["sample_id"] != "")
        & (manifest["path"] != "")
        & (manifest["sample_id"] != "nan")
        & (manifest["path"] != "nan")
    ].reset_index(drop=True)

    if manifest.empty:
        raise ValueError(
            "Manifest contains no valid entries"
        )

    if manifest["sample_id"].duplicated().any():
        duplicates = manifest.loc[
            manifest["sample_id"].duplicated(),
            "sample_id",
        ].tolist()

        raise ValueError(
            f"Duplicate sample_id values in manifest: "
            f"{duplicates}"
        )

    for path in manifest["path"]:
        if not Path(path).is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {path}"
            )

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(
    manifest_path,
    pixel_size,
    array_index,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    if pixel_size <= 0:
        raise ValueError(
            "--pixel_size must be > 0"
        )

    manifest = load_manifest(
        manifest_path
    )

    job_idx = array_index - 1

    if job_idx >= len(manifest):
        raise IndexError(
            f"Array index {array_index} exceeds "
            f"manifest entries ({len(manifest)})"
        )

    sample_id = str(
        manifest.iloc[job_idx]["sample_id"]
    )

    dataset_path = Path(
        str(manifest.iloc[job_idx]["path"])
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory for '{sample_id}' "
            f"does not exist: {dataset_path}"
        )

    process_dataset(
        dataset_path=dataset_path,
        pixel_size=pixel_size,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign filtered transcripts to segmented cells and nuclei using spatial polygons.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns per pixel used to convert transcript coordinates to pixels.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        pixel_size=args.pixel_size,
        array_index=args.array_index,
    )