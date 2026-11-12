#!/usr/bin/env python
import argparse
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile as tiff
from skimage.measure import find_contours

def extract_boundaries(seg, kind):
    rows = []
    for label in np.unique(seg):
        if label == 0:
            continue
        contours = find_contours(seg == label, 0.5)
        if not contours:
            warnings.warn(f"No contour found for {kind} label {label}")
            continue
        boundary = [(float(x), float(y)) for y, x in max(contours, key=len)]
        rows.append({f"{kind}_id": int(label), f"{kind}_boundary": boundary})
    return pd.DataFrame(rows, columns=[f"{kind}_id", f"{kind}_boundary"])

def process_tile(cell_file):
    prefix = cell_file.name.removesuffix("_cells.tif")
    res_dir = cell_file.parent
    nucleus_file = res_dir / f"{prefix}_nuclei.tif"
    outputs = [res_dir / f"{prefix}_{kind}_boundaries.parquet" for kind in ("cell", "nucleus")]
    if not nucleus_file.is_file():
        raise FileNotFoundError(f"Missing nucleus segmentation: {nucleus_file}")
    if all(p.exists() for p in outputs):
        return
    cells, nuclei = [np.squeeze(tiff.imread(p)) for p in (cell_file, nucleus_file)]
    if cells.ndim != 2 or nuclei.ndim != 2:
        raise ValueError(f"Expected 2D segmentation masks: {prefix}")
    if cells.shape != nuclei.shape:
        raise ValueError(f"Cell/nucleus shape mismatch: {prefix}")
    for seg, kind, output in zip((cells, nuclei), ("cell", "nucleus"), outputs):
        extract_boundaries(seg, kind).to_parquet(output, index=False)

def main(dataset_path):
    res_dir = Path(dataset_path) / "mesmer_results"
    if not res_dir.is_dir():
        raise FileNotFoundError(f"mesmer_results not found: {res_dir}")
    tiles = sorted(p for p in res_dir.glob("*_cells.tif") if p.is_file())
    if not tiles:
        raise FileNotFoundError(f"No cell segmentation TIFFs found: {res_dir}")
    for tile in tiles:
        process_tile(tile)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract cell and nuclear boundaries.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    args = parser.parse_args()
    main(args.dataset_path)