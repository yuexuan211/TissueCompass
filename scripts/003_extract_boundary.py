#!/usr/bin/env python

import argparse
import warnings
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
        contours = find_contours(seg == lab, 0.5)

        if len(contours) == 0:
            warnings.warn(f"No contour found for label {lab}")
            continue

        c = max(contours, key=len)
        boundary_dict[int(lab)] = [
            (float(x), float(y)) for y, x in c
        ]

    return boundary_dict

# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_tile(dataset_path, cell_file):
    res_dir = dataset_path / "mesmer_results"

    prefix = cell_file.name.replace(
        "_cells.tif",
        "",
    )

    cell_path = res_dir / cell_file.name
    nucleus_path = res_dir / f"{prefix}_nuclei.tif"
    cell_boundary_path = (
        res_dir / f"{prefix}_cell_boundaries.parquet"
    )
    nucleus_boundary_path = (
        res_dir / f"{prefix}_nucleus_boundaries.parquet"
    )

    if not cell_path.exists():
        raise FileNotFoundError(
            f"Missing cell segmentation: {cell_path}"
        )

    if not nucleus_path.exists():
        raise FileNotFoundError(
            f"Missing nucleus segmentation: {nucleus_path}"
        )

    if (
        cell_boundary_path.exists()
        and nucleus_boundary_path.exists()
    ):
        return

    seg_cells = tiff.imread(cell_path)
    seg_nuclei = tiff.imread(nucleus_path)

    if seg_cells.ndim != 2:
        seg_cells = np.squeeze(seg_cells)

    if seg_nuclei.ndim != 2:
        seg_nuclei = np.squeeze(seg_nuclei)

    if seg_cells.ndim != 2:
        raise ValueError(
            f"Cell segmentation is not 2D: "
            f"{cell_path}, shape={seg_cells.shape}"
        )

    if seg_nuclei.ndim != 2:
        raise ValueError(
            f"Nucleus segmentation is not 2D: "
            f"{nucleus_path}, shape={seg_nuclei.shape}"
        )

    if seg_cells.shape != seg_nuclei.shape:
        raise ValueError(
            f"Cell/nucleus shape mismatch for {prefix}: "
            f"{seg_cells.shape} vs {seg_nuclei.shape}"
        )

    cell_boundaries = extract_boundaries_dict(
        seg_cells
    )

    nucleus_boundaries = extract_boundaries_dict(
        seg_nuclei
    )

    cell_df = pd.DataFrame([
        {
            "cell_id": cell_id,
            "cell_boundary": boundary,
        }
        for cell_id, boundary in cell_boundaries.items()
    ])

    nucleus_df = pd.DataFrame([
        {
            "nucleus_id": nucleus_id,
            "nucleus_boundary": boundary,
        }
        for nucleus_id, boundary in nucleus_boundaries.items()
    ])

    cell_df.to_parquet(
        cell_boundary_path,
        index=False,
    )

    nucleus_df.to_parquet(
        nucleus_boundary_path,
        index=False,
    )

    if not cell_boundary_path.exists():
        raise RuntimeError(
            f"Cell boundary parquet was not created: "
            f"{cell_boundary_path}"
        )

    if not nucleus_boundary_path.exists():
        raise RuntimeError(
            f"Nucleus boundary parquet was not created: "
            f"{nucleus_boundary_path}"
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

    missing = required_columns - set(
        manifest.columns
    )

    if missing:
        raise ValueError(
            f"Manifest is missing required columns: "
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
# FIND TILES
# =========================================================
def find_tiles_for_dataset(dataset_path):
    dataset_path = Path(dataset_path)
    res_dir = dataset_path / "mesmer_results"

    if not res_dir.is_dir():
        raise FileNotFoundError(
            f"mesmer_results not found: {res_dir}"
        )

    cell_files = sorted(
        res_dir.glob("*_cells.tif")
    )

    if len(cell_files) == 0:
        raise FileNotFoundError(
            f"No cell segmentation TIFFs found in: "
            f"{res_dir}"
        )

    return [
        (dataset_path, cell_file)
        for cell_file in cell_files
    ]

# =========================================================
# MAIN
# =========================================================
def main(manifest_path, array_index, n_jobs):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    if n_jobs < 1:
        raise ValueError(
            "--n_jobs must be >= 1"
        )

    manifest = load_manifest(
        manifest_path
    )

    global_job_index = array_index - 1
    dataset_idx = global_job_index // n_jobs
    task_idx = global_job_index % n_jobs

    if dataset_idx >= len(manifest):
        raise IndexError(
            f"Array index {array_index} maps to dataset "
            f"index {dataset_idx}, but manifest contains "
            f"only {len(manifest)} datasets."
        )

    sample_id = manifest.iloc[
        dataset_idx
    ]["sample_id"]

    dataset_path = Path(
        manifest.iloc[dataset_idx]["path"]
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path does not exist for "
            f"'{sample_id}': {dataset_path}"
        )

    tiles = find_tiles_for_dataset(
        dataset_path
    )

    split_tiles = np.array_split(
        tiles,
        n_jobs,
    )

    my_tiles = split_tiles[
        task_idx
    ].tolist()

    if len(my_tiles) == 0:
        return

    for dataset_path, cell_file in my_tiles:
        process_tile(
            dataset_path,
            cell_file,
        )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract cell and nuclear boundaries from Mesmer segmentation masks using a TSV manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based global LSF array index, usually $LSB_JOBINDEX.")
    parser.add_argument("--n_jobs", type=int, default=50, help="Number of LSF jobs assigned to each dataset. Default: 50.")
    args = parser.parse_args()
    main(manifest_path=args.manifest, array_index=args.array_index, n_jobs=args.n_jobs)