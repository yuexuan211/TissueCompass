#!/usr/bin/env python

import os
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset_dir, pixel_size):
    cell_dir = dataset_dir / "mesmer_results"
    tx_file = dataset_dir / "filtered_math.parquet"
    cell_files = sorted(cell_dir.glob("*_cells.parquet"))
    nucleus_files = sorted(cell_dir.glob("*_nuclei.parquet"))

    if len(cell_files) == 0:
        raise FileNotFoundError(f"No *_cells.parquet files found in {cell_dir}")
    if len(nucleus_files) == 0:
        raise FileNotFoundError(f"No *_nuclei.parquet files found in {cell_dir}")
    if not tx_file.exists():
        raise FileNotFoundError(f"Missing transcript file: {tx_file}")

    # =====================================================
    # LOAD CELL DATA
    # =====================================================
    cell_list = []

    for file in cell_files:
        df = pd.read_parquet(file)
        if df.empty:
            continue
        if "fov" not in df.columns:
            df["fov"] = file.stem.replace("_cells", "")
        cell_list.append(df)

    if len(cell_list) == 0:
        raise ValueError("All cell parquet files are empty")

    cells = pd.concat(cell_list, ignore_index=True)

    # =====================================================
    # LOAD NUCLEUS DATA
    # =====================================================
    nucleus_list = []

    for file in nucleus_files:
        df = pd.read_parquet(file)
        if df.empty:
            continue
        if "fov" not in df.columns:
            df["fov"] = file.stem.replace("_nuclei", "")
        nucleus_list.append(df)

    if len(nucleus_list) == 0:
        raise ValueError("All nucleus parquet files are empty")

    nuclei = pd.concat(nucleus_list, ignore_index=True)

    # =====================================================
    # LOAD TRANSCRIPTS
    # =====================================================
    tx = pd.read_parquet(tx_file)
    required_tx = ["x_location", "y_location", "feature_name"]
    required_cells = ["cell_uid", "cell_boundary_global"]
    required_nuclei = ["nucleus_id", "nucleus_boundary_global"]

    for col in required_tx:
        if col not in tx.columns:
            raise ValueError(f"Transcript column missing: {col}")

    for col in required_cells:
        if col not in cells.columns:
            raise ValueError(f"Cell column missing: {col}")

    for col in required_nuclei:
        if col not in nuclei.columns:
            raise ValueError(f"Nucleus column missing: {col}")

    # =====================================================
    # SCALE TRANSCRIPTS
    # =====================================================
    tx["x"] = tx["x_location"] / pixel_size
    tx["y"] = tx["y_location"] / pixel_size

    # =====================================================
    # BUILD POLYGON FUNCTION
    # =====================================================
    def make_polygon(coords):
        try:
            if coords is None or len(coords) < 3:
                return None
            polygon = Polygon(coords)
            if polygon.is_empty:
                return None
            if not polygon.is_valid:
                polygon = polygon.buffer(0)
            return None if polygon.is_empty else polygon
        except Exception:
            return None

    # =====================================================
    # BUILD CELL POLYGONS
    # =====================================================
    cells["cell_poly"] = cells["cell_boundary_global"].apply(make_polygon)
    cells = cells[cells["cell_poly"].notna()].copy()

    if len(cells) == 0:
        raise ValueError("No valid cell polygons")

    # =====================================================
    # BUILD NUCLEUS POLYGONS
    # =====================================================
    nuclei["nuc_poly"] = nuclei["nucleus_boundary_global"].apply(make_polygon)
    nuclei = nuclei[nuclei["nuc_poly"].notna()].copy()

    if len(nuclei) == 0:
        raise ValueError("No valid nucleus polygons")

    # =====================================================
    # BUILD GEODATAFRAMES
    # =====================================================
    gdf_tx = gpd.GeoDataFrame(tx, geometry=gpd.points_from_xy(tx["x"], tx["y"]), crs=None)
    gdf_cells = gpd.GeoDataFrame(cells[["cell_uid", "cell_poly"]], geometry="cell_poly", crs=None)
    gdf_nuclei = gpd.GeoDataFrame(nuclei[["nucleus_id", "nuc_poly"]], geometry="nuc_poly", crs=None)

    # =====================================================
    # CELL SPATIAL JOIN
    # =====================================================
    tx_in_cell = gpd.sjoin(gdf_tx, gdf_cells, how="left", predicate="within")
    tx_in_cell_unique = tx_in_cell[~tx_in_cell.index.duplicated(keep="first")]

    # =====================================================
    # NUCLEUS SPATIAL JOIN
    # =====================================================
    tx_in_nucleus = gpd.sjoin(gdf_tx, gdf_nuclei, how="left", predicate="within")
    tx_in_nucleus_unique = tx_in_nucleus[~tx_in_nucleus.index.duplicated(keep="first")]

    # =====================================================
    # ASSIGN CELL UID
    # =====================================================
    gdf_tx["cell_uid"] = pd.NA
    cell_valid = tx_in_cell_unique["cell_uid"].notna()
    gdf_tx.loc[cell_valid.index[cell_valid], "cell_uid"] = tx_in_cell_unique.loc[cell_valid, "cell_uid"].values

    # =====================================================
    # ASSIGN NUCLEUS ID
    # =====================================================
    gdf_tx["nucleus_id"] = pd.NA
    nucleus_valid = tx_in_nucleus_unique["nucleus_id"].notna()
    gdf_tx.loc[nucleus_valid.index[nucleus_valid], "nucleus_id"] = tx_in_nucleus_unique.loc[nucleus_valid, "nucleus_id"].values

    # =====================================================
    # COMPARTMENT ASSIGNMENT
    # =====================================================
    gdf_tx["compartment"] = "outside"
    gdf_tx.loc[gdf_tx["cell_uid"].notna(), "compartment"] = "cytoplasm"
    gdf_tx.loc[gdf_tx["nucleus_id"].notna(), "compartment"] = "nucleus"

    # =====================================================
    # FILTER CYTOPLASM
    # =====================================================
    cyto = gdf_tx[gdf_tx["compartment"] == "cytoplasm"].copy()

    # =====================================================
    # CELL METADATA
    # =====================================================
    metadata_columns = ["cell_uid", "global_x", "global_y", "fov", "cell_area", "eccentricity", "major_minor_axis_ratio", "perimeter", "cell_boundary_global"]
    metadata_columns = [col for col in metadata_columns if col in cells.columns]
    cell_meta = cells[metadata_columns].drop_duplicates("cell_uid")

    # =====================================================
    # MERGE CELL METADATA
    # =====================================================
    final = cyto.merge(cell_meta, on="cell_uid", how="left")

    # =====================================================
    # FINAL COLUMNS
    # =====================================================
    output_columns = ["feature_name", "x", "y", "cell_uid", "global_x", "global_y", "fov", "cell_area", "eccentricity", "major_minor_axis_ratio", "perimeter", "cell_boundary_global"]
    output_columns = [col for col in output_columns if col in final.columns]
    final = final[output_columns].rename(columns={"x": "x_location", "y": "y_location"})
    output_file = dataset_dir / "math.parquet"
    final.to_parquet(output_file, index=False)

# =========================================================
# LOAD TSV MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")
    required_columns = ["dataset", "path"]
    missing = [col for col in required_columns if col not in manifest.columns]

    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    manifest = manifest.dropna(subset=required_columns).reset_index(drop=True)

    if len(manifest) == 0:
        raise ValueError("Manifest contains no valid entries")

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(root_dir, manifest_path, pixel_size, job_idx):
    root_dir = Path(root_dir)

    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")
    if job_idx < 1:
        raise ValueError("--job_idx must be >= 1")

    # =====================================================
    # LOAD MANIFEST
    # =====================================================
    manifest = load_manifest(manifest_path)

    # =====================================================
    # ONE JOB = ONE MANIFEST ROW
    # =====================================================
    job_idx_zero = job_idx - 1

    if job_idx_zero >= len(manifest):
        print(f"[EXIT] Job {job_idx} has no corresponding manifest entry", flush=True)
        return

    row = manifest.iloc[job_idx_zero]
    dataset = str(row["dataset"])
    dataset_dir = Path(str(row["path"]))

    if not dataset_dir.is_absolute():
        dataset_dir = root_dir / dataset_dir

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist for {dataset}: {dataset_dir}")

    # =====================================================
    # PROCESS
    # =====================================================
    process_dataset(dataset_dir=dataset_dir, pixel_size=pixel_size)

# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign filtered transcripts to segmented cells and nuclei using spatial polygons.")
    parser.add_argument("--root_dir", type=Path, required=True, help="Root directory used to resolve relative manifest paths.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing dataset and path columns.")
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns per pixel used to convert transcript coordinates to pixels.")
    parser.add_argument("--job_idx", type=int, default=None, help="1-based LSF array index. If omitted, use LSB_JOBINDEX.")
    args = parser.parse_args()

    if args.job_idx is not None:
        job_idx = args.job_idx
    elif "LSB_JOBINDEX" in os.environ:
        job_idx = int(os.environ["LSB_JOBINDEX"])
    else:
        raise ValueError("No job index provided. Use --job_idx or submit through LSF.")

    main(root_dir=args.root_dir, manifest_path=args.manifest, pixel_size=args.pixel_size, job_idx=job_idx)