#!/usr/bin/env python

import argparse
import traceback
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import tifffile as tiff

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# PARSE XY FROM FILENAME
# =========================================================
def parse_coords(fov_name):
    import re

    m = re.search(r"y(\d+)_x(\d+)", fov_name)
    if m is None:
        return 0, 0

    y = int(m.group(1))
    x = int(m.group(2))
    return x, y

# =========================================================
# SHIFT BOUNDARY
# =========================================================
def shift_boundary(coords, dx, dy):
    if coords is None:
        return None
    return [(x + dx, y + dy) for x, y in coords]

# =========================================================
# STITCH CELL DATA
# =========================================================
def stitch_cells(res_dir, cell_files, tile_size, margin):
    centroid_list = []
    boundary_list = []

    left = margin
    right = tile_size - margin
    top = margin
    bottom = tile_size - margin

    for cfile in cell_files:
        prefix = cfile.name.replace("_cells.parquet", "")
        bfile = res_dir / f"{prefix}_cell_boundaries.parquet"

        if not bfile.exists():
            warnings.warn(f"Missing cell boundary: {bfile.name}")
            continue

        try:
            cdf = pd.read_parquet(cfile)
            bdf = pd.read_parquet(bfile)
            cdf["fov"] = prefix
            bdf["fov"] = prefix
            centroid_list.append(cdf)
            boundary_list.append(bdf)
        except Exception as e:
            warnings.warn(f"Error loading cell tile {prefix}: {e}")

    if len(centroid_list) == 0:
        warnings.warn("No valid cell tiles")
        return None

    cells = pd.concat(centroid_list, ignore_index=True)
    cell_boundaries = pd.concat(boundary_list, ignore_index=True)

    cells = cells.rename(columns={"centroid_x": "cell_centroid_x", "centroid_y": "cell_centroid_y"})
    cells["cell_id"] = cells["cell_id"].astype(int)
    cell_boundaries["cell_id"] = cell_boundaries["cell_id"].astype(int)
    cells["cell_uid"] = cells["fov"] + "_" + cells["cell_id"].astype(str)
    cell_boundaries["cell_uid"] = cell_boundaries["fov"] + "_" + cell_boundaries["cell_id"].astype(str)

    cells = cells.merge(cell_boundaries[["cell_uid", "cell_boundary"]], on="cell_uid", how="left")
    cells = cells[cells["cell_boundary"].notna()].copy()

    if len(cells) == 0:
        warnings.warn("No cells with valid boundaries")
        return None

    coords = cells["fov"].apply(parse_coords)
    cells["x_offset"] = [c[0] for c in coords]
    cells["y_offset"] = [c[1] for c in coords]
    cells["global_x"] = cells["cell_centroid_x"] + cells["x_offset"]
    cells["global_y"] = cells["cell_centroid_y"] + cells["y_offset"]
    cells["cell_boundary_global"] = cells.apply(lambda r: shift_boundary(r["cell_boundary"], r["x_offset"], r["y_offset"]), axis=1)

    x = cells["cell_centroid_x"]
    y = cells["cell_centroid_y"]
    keep = (x > left) & (x < right) & (y > top) & (y < bottom)
    cells = cells[keep].copy()
    cells["fov"] = cells["fov"].str.replace("^boost_dapi_", "", regex=True)

    return cells

# =========================================================
# STITCH NUCLEUS DATA
# =========================================================
def stitch_nuclei(res_dir, nucleus_files, tile_size, margin):
    centroid_list = []
    boundary_list = []

    left = margin
    right = tile_size - margin
    top = margin
    bottom = tile_size - margin

    for nfile in nucleus_files:
        prefix = nfile.name.replace("_nuclei.parquet", "")
        bfile = res_dir / f"{prefix}_nucleus_boundaries.parquet"

        if not bfile.exists():
            warnings.warn(f"Missing nucleus boundary: {bfile.name}")
            continue

        try:
            ndf = pd.read_parquet(nfile)
            bdf = pd.read_parquet(bfile)
            ndf["fov"] = prefix
            bdf["fov"] = prefix
            centroid_list.append(ndf)
            boundary_list.append(bdf)
        except Exception as e:
            warnings.warn(f"Error loading nucleus tile {prefix}: {e}")

    if len(centroid_list) == 0:
        warnings.warn("No valid nucleus tiles")
        return None

    nuclei = pd.concat(centroid_list, ignore_index=True)
    nucleus_boundaries = pd.concat(boundary_list, ignore_index=True)

    nuclei["nucleus_id"] = nuclei["nucleus_id"].astype(int)
    nucleus_boundaries["nucleus_id"] = nucleus_boundaries["nucleus_id"].astype(int)
    nuclei["nucleus_uid"] = nuclei["fov"] + "_" + nuclei["nucleus_id"].astype(str)
    nucleus_boundaries["nucleus_uid"] = nucleus_boundaries["fov"] + "_" + nucleus_boundaries["nucleus_id"].astype(str)

    nuclei = nuclei.merge(nucleus_boundaries[["nucleus_uid", "nucleus_boundary"]], on="nucleus_uid", how="left")
    nuclei = nuclei[nuclei["nucleus_boundary"].notna()].copy()

    if len(nuclei) == 0:
        warnings.warn("No nuclei with valid boundaries")
        return None

    coords = nuclei["fov"].apply(parse_coords)
    nuclei["x_offset"] = [c[0] for c in coords]
    nuclei["y_offset"] = [c[1] for c in coords]
    nuclei["global_x"] = nuclei["centroid_x"] + nuclei["x_offset"]
    nuclei["global_y"] = nuclei["centroid_y"] + nuclei["y_offset"]
    nuclei["nucleus_boundary_global"] = nuclei.apply(lambda r: shift_boundary(r["nucleus_boundary"], r["x_offset"], r["y_offset"]), axis=1)

    x = nuclei["centroid_x"]
    y = nuclei["centroid_y"]
    keep = (x > left) & (x < right) & (y > top) & (y < bottom)
    nuclei = nuclei[keep].copy()
    nuclei["fov"] = nuclei["fov"].str.replace("^boost_dapi_", "", regex=True)

    return nuclei

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset, dataset_path, tile_size, overlap):
    dataset_path = Path(dataset_path)
    res_dir = dataset_path / "mesmer_results"
    cell_out_path = dataset_path / "stitched_cells.parquet"
    nucleus_out_path = dataset_path / "stitched_nuclei.parquet"
    margin = overlap // 2

    if not res_dir.exists():
        warnings.warn(f"mesmer_results not found for {dataset}: {res_dir}")
        return

    if cell_out_path.exists() and nucleus_out_path.exists():
        return

    cell_files = sorted(res_dir.glob("*_cells.parquet"))
    nucleus_files = sorted(res_dir.glob("*_nuclei.parquet"))
    cells = None
    nuclei = None

    if len(cell_files) > 0:
        cells = stitch_cells(res_dir, cell_files, tile_size, margin)
    else:
        warnings.warn(f"No cell files found for {dataset}")

    if len(nucleus_files) > 0:
        nuclei = stitch_nuclei(res_dir, nucleus_files, tile_size, margin)
    else:
        warnings.warn(f"No nucleus files found for {dataset}")

    if cells is not None:
        cells.to_parquet(cell_out_path, index=False)

    if nuclei is not None:
        nuclei.to_parquet(nucleus_out_path, index=False)

# =========================================================
# LOAD TSV MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")
    required_columns = {"dataset", "path"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    manifest = manifest[["dataset", "path"]].copy()
    manifest["dataset"] = manifest["dataset"].astype(str)
    manifest["path"] = manifest["path"].astype(str)

    if manifest["dataset"].duplicated().any():
        duplicates = manifest.loc[manifest["dataset"].duplicated(), "dataset"].tolist()
        raise ValueError(f"Duplicate dataset labels in manifest: {duplicates}")

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(manifest_path, array_index, tile_size, overlap):
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")
    if tile_size <= 0:
        raise ValueError("--tile_size must be > 0")
    if overlap < 0:
        raise ValueError("--overlap must be >= 0")
    if overlap >= tile_size:
        raise ValueError("--overlap must be smaller than tile_size")

    manifest = load_manifest(manifest_path)
    job_idx = array_index - 1

    if job_idx >= len(manifest):
        warnings.warn(f"Array index {array_index} has no corresponding manifest entry. Valid array indices: 1-{len(manifest)}")
        return

    row = manifest.iloc[job_idx]
    dataset = row["dataset"]
    dataset_path = Path(row["path"])

    if not dataset_path.exists():
        raise FileNotFoundError(f"Path for dataset '{dataset}' does not exist: {dataset_path}")

    try:
        process_dataset(dataset=dataset, dataset_path=dataset_path, tile_size=tile_size, overlap=overlap)
    except Exception:
        print(f"[ERROR] Failed processing dataset '{dataset}'", flush=True)
        traceback.print_exc()
        raise

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch Mesmer cell and nuclear segmentation results from overlapping tiles using a TSV manifest.")
    parser.add_argument("--manifest", required=True, help="TSV manifest containing dataset and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index. Typically $LSB_JOBINDEX.")
    parser.add_argument("--tile_size", type=int, default=1024, help="Tile size in pixels. Default: 1024.")
    parser.add_argument("--overlap", type=int, default=100, help="Tile overlap in pixels. Default: 100.")
    args = parser.parse_args()

    main(manifest_path=args.manifest, array_index=args.array_index, tile_size=args.tile_size, overlap=args.overlap)