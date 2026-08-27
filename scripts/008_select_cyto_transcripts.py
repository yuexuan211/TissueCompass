#!/usr/bin/env python

import argparse
from pathlib import Path
import warnings
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

warnings.filterwarnings("default")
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

    cell_file = dataset_path / "stitched_cells.parquet"
    nucleus_file = dataset_path / "stitched_nuclei.parquet"
    tx_file = dataset_path / "filtered_transcripts.parquet"

    if not cell_file.exists():
        raise FileNotFoundError(f"Missing stitched cell file: {cell_file}")

    if not nucleus_file.exists():
        raise FileNotFoundError(f"Missing stitched nucleus file: {nucleus_file}")

    if not tx_file.exists():
        raise FileNotFoundError(f"Missing transcript file: {tx_file}")

    # =====================================================
    # LOAD STITCHED CELL DATA
    # =====================================================
    cells = pd.read_parquet(cell_file)

    if cells.empty:
        raise ValueError(f"Stitched cell file is empty: {cell_file}")

    required_cells = ["cell_uid", "cell_boundary_global"]

    for col in required_cells:
        if col not in cells.columns:
            raise ValueError(f"Cell column missing: {col}")

    # =====================================================
    # LOAD STITCHED NUCLEUS DATA
    # =====================================================
    nuclei = pd.read_parquet(nucleus_file)

    if nuclei.empty:
        raise ValueError(f"Stitched nucleus file is empty: {nucleus_file}")

    required_nuclei = ["nucleus_id", "nucleus_boundary_global"]

    for col in required_nuclei:
        if col not in nuclei.columns:
            raise ValueError(f"Nucleus column missing: {col}")

    # =====================================================
    # LOAD TRANSCRIPTS
    # =====================================================
    tx = pd.read_parquet(tx_file)

    if tx.empty:
        raise ValueError(f"Transcript file is empty: {tx_file}")

    required_tx = ["x_location", "y_location", "feature_name"]

    for col in required_tx:
        if col not in tx.columns:
            raise ValueError(f"Transcript column missing: {col}")

    # =====================================================
    # SCALE TRANSCRIPTS
    #
    # Transcript x_location/y_location are in microns.
    # Stitched cell/nucleus boundaries are in pixels.
    #
    # Therefore:
    #     microns / microns_per_pixel = pixels
    # =====================================================
    tx["x"] = tx["x_location"] / pixel_size
    tx["y"] = tx["y_location"] / pixel_size

    if not np.isfinite(tx["x"]).all():
        raise ValueError(f"Transcript x coordinates contain NaN or Inf: {tx_file}")

    if not np.isfinite(tx["y"]).all():
        raise ValueError(f"Transcript y coordinates contain NaN or Inf: {tx_file}")

    tx = tx.reset_index(drop=True)
    tx["tx_index"] = tx.index

    # =====================================================
    # BUILD CELL POLYGONS
    # =====================================================
    cells["cell_poly"] = cells["cell_boundary_global"].apply(make_polygon)
    cells = cells[cells["cell_poly"].notna()].copy()

    if cells.empty:
        raise ValueError(f"No valid cell polygons found in {cell_file}")

    # =====================================================
    # BUILD NUCLEUS POLYGONS
    # =====================================================
    nuclei["nuc_poly"] = nuclei["nucleus_boundary_global"].apply(make_polygon)
    nuclei = nuclei[nuclei["nuc_poly"].notna()].copy()

    if nuclei.empty:
        raise ValueError(f"No valid nucleus polygons found in {nucleus_file}")

    # =====================================================
    # BUILD GEODATAFRAMES
    # =====================================================
    gdf_tx = gpd.GeoDataFrame(tx, geometry=gpd.points_from_xy(tx["x"], tx["y"]), crs=None)

    gdf_cells = gpd.GeoDataFrame(cells[["cell_uid", "cell_poly"]], geometry="cell_poly", crs=None)

    gdf_nuclei = gpd.GeoDataFrame(nuclei[["nucleus_id", "nuc_poly"]], geometry="nuc_poly", crs=None)

    # =====================================================
    # CELL SPATIAL JOIN
    # =====================================================
    tx_in_cell = gpd.sjoin(gdf_tx[["tx_index", "geometry"]], gdf_cells, how="left", predicate="within")
    tx_in_cell = tx_in_cell.reset_index(drop=True)
    tx_in_cell = tx_in_cell.drop_duplicates(subset="tx_index", keep="first")

    # =====================================================
    # NUCLEUS SPATIAL JOIN
    # =====================================================
    tx_in_nucleus = gpd.sjoin(gdf_tx[["tx_index", "geometry"]], gdf_nuclei, how="left", predicate="within")
    tx_in_nucleus = tx_in_nucleus.reset_index(drop=True)
    tx_in_nucleus = tx_in_nucleus.drop_duplicates(subset="tx_index", keep="first")

    # =====================================================
    # ASSIGN CELL UID
    # =====================================================
    gdf_tx["cell_uid"] = pd.NA

    cell_valid = tx_in_cell["cell_uid"].notna()
    cell_indices = tx_in_cell.loc[cell_valid, "tx_index"].to_numpy()
    cell_values = tx_in_cell.loc[cell_valid, "cell_uid"].to_numpy()

    gdf_tx.loc[cell_indices, "cell_uid"] = cell_values

    # =====================================================
    # ASSIGN NUCLEUS ID
    # =====================================================
    gdf_tx["nucleus_id"] = pd.NA

    nucleus_valid = tx_in_nucleus["nucleus_id"].notna()
    nucleus_indices = tx_in_nucleus.loc[nucleus_valid, "tx_index"].to_numpy()
    nucleus_values = tx_in_nucleus.loc[nucleus_valid, "nucleus_id"].to_numpy()

    gdf_tx.loc[nucleus_indices, "nucleus_id"] = nucleus_values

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

    if cyto.empty:
        raise RuntimeError(f"No cytoplasmic transcripts found in {dataset_path}")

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

    if final.empty:
        raise RuntimeError(f"No cytoplasmic transcripts remain for {dataset_path}")

    # =====================================================
    # SAVE OUTPUT
    # =====================================================
    output_file = dataset_path / "math.parquet"
    final.to_parquet(output_file, index=False)

    if not output_file.exists():
        raise RuntimeError(f"Output was not created: {output_file}")

    print(f"[DONE] {dataset_path}")
    print(f"       Input transcripts: {len(tx):,}")
    print(f"       Cytoplasmic transcripts: {len(final):,}")
    print(f"       Cells represented: {final['cell_uid'].nunique():,}")
    print(f"       Output: {output_file}")


# =========================================================
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")

    required_columns = {"sample_id", "path"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    manifest = manifest[["sample_id", "path"]].copy()
    manifest["sample_id"] = manifest["sample_id"].astype(str).str.strip()
    manifest["path"] = manifest["path"].astype(str).str.strip()

    manifest = manifest[
        (manifest["sample_id"] != "")
        & (manifest["path"] != "")
        & (manifest["sample_id"] != "nan")
        & (manifest["path"] != "nan")
    ].reset_index(drop=True)

    if manifest.empty:
        raise ValueError("Manifest contains no valid entries")

    if manifest["sample_id"].duplicated().any():
        duplicates = manifest.loc[manifest["sample_id"].duplicated(), "sample_id"].tolist()
        raise ValueError(f"Duplicate sample_id values in manifest: {duplicates}")

    for path in manifest["path"]:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {path}")

    return manifest


# =========================================================
# MAIN
# =========================================================
def main(manifest_path, pixel_size, array_index):
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    if pixel_size <= 0:
        raise ValueError("--pixel_size must be > 0")

    manifest = load_manifest(manifest_path)
    job_idx = array_index - 1

    if job_idx >= len(manifest):
        raise IndexError(f"Array index {array_index} exceeds manifest entries ({len(manifest)})")

    sample_id = str(manifest.iloc[job_idx]["sample_id"])
    dataset_path = Path(str(manifest.iloc[job_idx]["path"]))

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory for '{sample_id}' does not exist: {dataset_path}")

    print(f"[START] sample={sample_id}")
    print(f"[START] dataset={dataset_path}")

    process_dataset(dataset_path=dataset_path, pixel_size=pixel_size)


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign filtered transcripts to stitched Mesmer cells and nuclei using global spatial polygons.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns per pixel used to convert transcript coordinates to pixels.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    args = parser.parse_args()
    main(manifest_path=args.manifest, pixel_size=args.pixel_size, array_index=args.array_index)