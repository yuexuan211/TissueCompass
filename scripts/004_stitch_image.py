#!/usr/bin/env python

import argparse
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("default")

# =========================================================
# PARSE XY FROM FILENAME
# =========================================================
def parse_coords(fov_name):
    match = re.search(r"y(\d+)_x(\d+)", fov_name)

    if match is None:
        raise ValueError(
            f"Could not parse y/x coordinates from FOV name: {fov_name}"
        )

    y = int(match.group(1))
    x = int(match.group(2))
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
            raise FileNotFoundError(
                f"Missing cell boundary: {bfile}"
            )

        cdf = pd.read_parquet(cfile)
        bdf = pd.read_parquet(bfile)
        prefix = cfile.name.replace("_cells.parquet", "")
        prefix = re.sub(r"^boost_dapi_", "", prefix)
        cdf["fov"] = prefix
        bdf["fov"] = prefix

        centroid_list.append(cdf)
        boundary_list.append(bdf)

    if len(centroid_list) == 0:
        raise RuntimeError(
            "No valid cell tiles found."
        )

    cells = pd.concat(
        centroid_list,
        ignore_index=True,
    )

    cell_boundaries = pd.concat(
        boundary_list,
        ignore_index=True,
    )

    required_cell_columns = {
        "cell_id",
        "centroid_x",
        "centroid_y",
    }

    missing = required_cell_columns - set(
        cells.columns
    )

    if missing:
        raise ValueError(
            f"Cell parquet files are missing columns: "
            f"{sorted(missing)}"
        )

    if "cell_id" not in cell_boundaries.columns:
        raise ValueError(
            "Cell boundary files are missing 'cell_id'."
        )

    if "cell_boundary" not in cell_boundaries.columns:
        raise ValueError(
            "Cell boundary files are missing 'cell_boundary'."
        )

    cells = cells.rename(
        columns={
            "centroid_x": "cell_centroid_x",
            "centroid_y": "cell_centroid_y",
        }
    )

    cells["cell_id"] = cells["cell_id"].astype(int)
    cell_boundaries["cell_id"] = (
        cell_boundaries["cell_id"].astype(int)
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

    cells = cells.merge(
        cell_boundaries[
            ["cell_uid", "cell_boundary"]
        ],
        on="cell_uid",
        how="left",
    )

    missing_boundaries = (
        cells["cell_boundary"].isna()
    )

    if missing_boundaries.any():
        raise RuntimeError(
            f"{missing_boundaries.sum()} cells are missing "
            f"cell boundaries."
        )

    coords = cells["fov"].apply(parse_coords)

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

    cells["cell_boundary_global"] = cells.apply(
        lambda r: shift_boundary(
            r["cell_boundary"],
            r["x_offset"],
            r["y_offset"],
        ),
        axis=1,
    )

    x = cells["cell_centroid_x"]
    y = cells["cell_centroid_y"]

    keep = (
        (x > left)
        & (x < right)
        & (y > top)
        & (y < bottom)
    )

    cells = cells[keep].copy()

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
        prefix = nfile.name.replace(
            "_nuclei.parquet",
            "",
        )

        bfile = (
            res_dir
            / f"{prefix}_nucleus_boundaries.parquet"
        )

        if not bfile.exists():
            raise FileNotFoundError(
                f"Missing nucleus boundary: {bfile}"
            )

        ndf = pd.read_parquet(nfile)
        bdf = pd.read_parquet(bfile)

        prefix = nfile.name.replace("_nuclei.parquet", "",)

        prefix = re.sub(r"^boost_dapi_", "", prefix,)

        ndf["fov"] = prefix
        bdf["fov"] = prefix

        centroid_list.append(ndf)
        boundary_list.append(bdf)

    if len(centroid_list) == 0:
        raise RuntimeError(
            "No valid nucleus tiles found."
        )

    nuclei = pd.concat(
        centroid_list,
        ignore_index=True,
    )

    nucleus_boundaries = pd.concat(
        boundary_list,
        ignore_index=True,
    )

    required_nucleus_columns = {
        "nucleus_id",
        "centroid_x",
        "centroid_y",
    }

    missing = (
        required_nucleus_columns
        - set(nuclei.columns)
    )

    if missing:
        raise ValueError(
            f"Nucleus parquet files are missing columns: "
            f"{sorted(missing)}"
        )

    if "nucleus_id" not in nucleus_boundaries.columns:
        raise ValueError(
            "Nucleus boundary files are missing "
            "'nucleus_id'."
        )

    if "nucleus_boundary" not in nucleus_boundaries.columns:
        raise ValueError(
            "Nucleus boundary files are missing "
            "'nucleus_boundary'."
        )

    nuclei["nucleus_id"] = (
        nuclei["nucleus_id"].astype(int)
    )

    nucleus_boundaries["nucleus_id"] = (
        nucleus_boundaries["nucleus_id"].astype(int)
    )

    nuclei["nucleus_uid"] = (
        nuclei["fov"]
        + "_"
        + nuclei["nucleus_id"].astype(str)
    )

    nucleus_boundaries["nucleus_uid"] = (
        nucleus_boundaries["fov"]
        + "_"
        + nucleus_boundaries["nucleus_id"].astype(str)
    )

    nuclei = nuclei.merge(
        nucleus_boundaries[
            ["nucleus_uid", "nucleus_boundary"]
        ],
        on="nucleus_uid",
        how="left",
    )

    missing_boundaries = (
        nuclei["nucleus_boundary"].isna()
    )

    if missing_boundaries.any():
        raise RuntimeError(
            f"{missing_boundaries.sum()} nuclei are missing "
            f"nucleus boundaries."
        )

    coords = nuclei["fov"].apply(parse_coords)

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

    nuclei["nucleus_boundary_global"] = nuclei.apply(
        lambda r: shift_boundary(
            r["nucleus_boundary"],
            r["x_offset"],
            r["y_offset"],
        ),
        axis=1,
    )

    x = nuclei["centroid_x"]
    y = nuclei["centroid_y"]

    keep = (
        (x > left)
        & (x < right)
        & (y > top)
        & (y < bottom)
    )

    nuclei = nuclei[keep].copy()

    return nuclei

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(
    sample_id,
    dataset_path,
    tile_size,
    overlap,
):
    dataset_path = Path(dataset_path)

    res_dir = dataset_path / "mesmer_results"

    cell_out_path = (
        dataset_path / "stitched_cells.parquet"
    )

    nucleus_out_path = (
        dataset_path / "stitched_nuclei.parquet"
    )

    margin = overlap // 2

    if not res_dir.is_dir():
        raise FileNotFoundError(
            f"mesmer_results not found for "
            f"{sample_id}: {res_dir}"
        )

    if (
        cell_out_path.exists()
        and nucleus_out_path.exists()
    ):
        return

    cell_files = sorted(
        res_dir.glob("*_cells.parquet")
    )

    nucleus_files = sorted(
        res_dir.glob("*_nuclei.parquet")
    )

    if len(cell_files) == 0:
        raise FileNotFoundError(
            f"No cell parquet files found for "
            f"{sample_id} in {res_dir}"
        )

    if len(nucleus_files) == 0:
        raise FileNotFoundError(
            f"No nucleus parquet files found for "
            f"{sample_id} in {res_dir}"
        )

    cells = stitch_cells(
        res_dir,
        cell_files,
        tile_size,
        margin,
    )

    nuclei = stitch_nuclei(
        res_dir,
        nucleus_files,
        tile_size,
        margin,
    )

    cells.to_parquet(
        cell_out_path,
        index=False,
    )

    nuclei.to_parquet(
        nucleus_out_path,
        index=False,
    )

    if not cell_out_path.exists():
        raise RuntimeError(
            f"Stitched cell output was not created: "
            f"{cell_out_path}"
        )

    if not nucleus_out_path.exists():
        raise RuntimeError(
            f"Stitched nucleus output was not created: "
            f"{nucleus_out_path}"
        )

# =========================================================
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest does not exist: {manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path,
        sep="\t",
    )

    required_columns = {
        "sample_id",
        "path",
    }

    missing = required_columns - set(
        manifest.columns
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
            "Manifest contains no valid entries."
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
    array_index,
    tile_size,
    overlap,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    if tile_size <= 0:
        raise ValueError(
            "--tile_size must be > 0"
        )

    if overlap < 0:
        raise ValueError(
            "--overlap must be >= 0"
        )

    if overlap >= tile_size:
        raise ValueError(
            "--overlap must be smaller than tile_size"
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

    row = manifest.iloc[job_idx]

    sample_id = row["sample_id"]
    dataset_path = Path(row["path"])

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path for '{sample_id}' "
            f"does not exist: {dataset_path}"
        )

    process_dataset(
        sample_id=sample_id,
        dataset_path=dataset_path,
        tile_size=tile_size,
        overlap=overlap,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch Mesmer cell and nuclear segmentation results from overlapping tiles using a TSV manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    parser.add_argument("--tile_size", type=int, default=1024, help="Tile size in pixels. Default: 1024.")
    parser.add_argument("--overlap", type=int, default=100, help="Tile overlap in pixels. Default: 100.")
    args = parser.parse_args()
    main(manifest_path=args.manifest, array_index=args.array_index, tile_size=args.tile_size, overlap=args.overlap)