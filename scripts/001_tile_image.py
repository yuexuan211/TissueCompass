#!/usr/bin/env python

import argparse
import os
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from tifffile import imwrite, TiffFile

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# MEMBRANE ENHANCEMENT
# =========================================================

def enhance_membrane(img):
    img = img.astype(np.float32)
    p1, p99 = np.percentile(img, (1, 99))
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)
    img = img**0.7
    img = img - 0.1
    img[img < 0] = 0
    return img

# =========================================================
# GENERATE TILE COORDINATES
# =========================================================
def generate_tile_coords(shape, crop_size=(1024, 1024), overlap=100):
    h, w = shape
    crop_h, crop_w = crop_size
    step_y = crop_h - overlap
    step_x = crop_w - overlap

    if step_y <= 0 or step_x <= 0:
        raise ValueError("Overlap must be smaller than crop size.")

    if crop_h > h or crop_w > w:
        return []

    coords = []
    fov_counter = 0

    # -----------------------------------------------------
    # MAIN GRID
    # -----------------------------------------------------

    for y in range(0, h - crop_h + 1, step_y):
        for x in range(0, w - crop_w + 1, step_x):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM EDGE
    # -----------------------------------------------------

    if (h - crop_h) % step_y != 0:
        y = h - crop_h
        for x in range(0, w - crop_w + 1, step_x):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # RIGHT EDGE
    # -----------------------------------------------------

    if (w - crop_w) % step_x != 0:
        x = w - crop_w
        for y in range(0, h - crop_h + 1, step_y):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM RIGHT
    # -----------------------------------------------------

    if (h - crop_h) % step_y != 0 and (w - crop_w) % step_x != 0:
        coords.append((fov_counter, h - crop_h, w - crop_w))

    return coords

# =========================================================
# FIND INPUT IMAGES
# =========================================================
def find_input_images(dataset_path):
    dapi_files = sorted([f for f in os.listdir(dataset_path) if f.endswith("ome.tif") and "ch0000_" in f])
    mem_files = sorted([f for f in os.listdir(dataset_path) if f.endswith("ome.tif") and "ch0001_" in f])

    if len(dapi_files) == 0:
        raise FileNotFoundError(f"No DAPI file found in {dataset_path}")

    if len(mem_files) == 0:
        raise FileNotFoundError(f"No membrane file found in {dataset_path}")

    if len(dapi_files) > 1:
        raise RuntimeError(f"Multiple DAPI files found in {dataset_path}: {dapi_files}")

    if len(mem_files) > 1:
        raise RuntimeError(f"Multiple membrane files found in {dataset_path}: {mem_files}")

    return dataset_path / dapi_files[0], dataset_path / mem_files[0]

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset_path, task_id, crop_size, overlap, n_jobs):
    dataset_path = Path(dataset_path)
    dapi_path, mem_path = find_input_images(dataset_path)

    with TiffFile(dapi_path) as tif:
        dapi = tif.pages[0].asarray()

    with TiffFile(mem_path) as tif:
        membrane = tif.pages[0].asarray()

    if dapi.shape != membrane.shape:
        raise ValueError(f"DAPI and membrane image dimensions do not match: {dapi.shape} vs {membrane.shape}")

    membrane = enhance_membrane(membrane)

    # -----------------------------------------------------
    # OUTPUT DIRECTORIES
    # -----------------------------------------------------
    dapi_out = dataset_path / "boost_dapi_tile"
    mem_out = dataset_path / "boost_membrane_tile"
    dapi_out.mkdir(exist_ok=True)
    mem_out.mkdir(exist_ok=True)

    # -----------------------------------------------------
    # GENERATE TILE COORDINATES
    # -----------------------------------------------------
    coords = generate_tile_coords(dapi.shape, crop_size=crop_size, overlap=overlap)

    if len(coords) == 0:
        raise RuntimeError(f"No tiles generated for {dataset_path}. Check image and crop size.")

    # -----------------------------------------------------
    # SPLIT TILES AMONG ARRAY JOBS
    # -----------------------------------------------------
    split_coords = np.array_split(coords, n_jobs)

    if task_id >= len(split_coords):
        raise IndexError(f"Task index {task_id} exceeds available task range for {dataset_path}")

    my_tiles = split_coords[task_id]

    if len(my_tiles) == 0:
        return

    # -----------------------------------------------------
    # PROCESS TILES
    # -----------------------------------------------------
    for fov, y, x in my_tiles:
        dapi_crop = dapi[y:y + crop_size[0], x:x + crop_size[1]]
        mem_crop = membrane[y:y + crop_size[0], x:x + crop_size[1]]

        dapi_name = f"boost_dapi_fov{fov}_y{y}_x{x}.tif"
        mem_name = f"boost_membrane_fov{fov}_y{y}_x{x}.tif"

        imwrite(dapi_out / dapi_name, dapi_crop.astype(np.float32))
        imwrite(mem_out / mem_name, mem_crop.astype(np.float32))

# =========================================================
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")

    required_columns = {"sample_id", "path"}
    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    if manifest.empty:
        raise ValueError("Manifest contains no datasets.")

    manifest["sample_id"] = manifest["sample_id"].astype(str).str.strip()
    manifest["path"] = manifest["path"].astype(str).str.strip()

    if manifest["sample_id"].duplicated().any():
        duplicated = manifest.loc[manifest["sample_id"].duplicated(), "sample_id"].tolist()
        raise ValueError(f"Duplicate sample_id values in manifest: {duplicated}")

    for path in manifest["path"]:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {path}")

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(manifest_path, array_index, n_jobs, crop_size, overlap):
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    if n_jobs < 1:
        raise ValueError("--n_jobs must be >= 1")

    if len(crop_size) != 2:
        raise ValueError("--crop_size requires HEIGHT WIDTH")

    crop_h, crop_w = crop_size

    if crop_h <= 0 or crop_w <= 0:
        raise ValueError("Crop dimensions must be positive.")

    if overlap < 0:
        raise ValueError("--overlap must be >= 0")

    if overlap >= min(crop_h, crop_w):
        raise ValueError("Overlap must be smaller than both crop dimensions.")

    manifest = load_manifest(manifest_path)

    # -----------------------------------------------------
    # MAP GLOBAL ARRAY INDEX
    # -----------------------------------------------------
    global_job_index = array_index - 1
    n_datasets = len(manifest)
    total_jobs = n_datasets * n_jobs

    if global_job_index >= total_jobs:
        raise IndexError(f"Array index {array_index} exceeds required range 1-{total_jobs}")

    dataset_idx = global_job_index // n_jobs
    task_idx = global_job_index % n_jobs

    dataset_path = Path(manifest.iloc[dataset_idx]["path"])

    # -----------------------------------------------------
    # PROCESS DATASET
    # -----------------------------------------------------
    process_dataset(
        dataset_path=dataset_path,
        task_id=task_idx,
        crop_size=crop_size,
        overlap=overlap,
        n_jobs=n_jobs,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate DAPI and enhanced membrane tiles from imaging datasets.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based global LSF job-array index. Usually $LSB_JOBINDEX.")
    parser.add_argument("--n_jobs", type=int, default=50, help="Number of array jobs assigned to each dataset. Default: 50.")
    parser.add_argument("--crop_size", type=int, nargs=2, default=[1024, 1024], metavar=("HEIGHT", "WIDTH"), help="Tile size in pixels. Default: 1024 1024.")
    parser.add_argument("--overlap", type=int, default=100, help="Tile overlap in pixels. Default: 100.")

    args = parser.parse_args()

    main(
        manifest_path=args.manifest,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
        crop_size=tuple(args.crop_size),
        overlap=args.overlap,
    )