#!/usr/bin/env python
import argparse
import re
from pathlib import Path
import pandas as pd

def parse_coords(fov):
    match = re.search(r"y(\d+)_x(\d+)", fov)
    if match is None:
        raise ValueError(f"Could not parse coordinates: {fov}")
    return int(match.group(2)), int(match.group(1))

def shift_boundary(coords, dx, dy):
    return None if coords is None else [(x + dx, y + dy) for x, y in coords]

def stitch_objects(res_dir, files, kind, tile_size, margin, allowed_fovs=None):
    objects, boundaries, valid_fovs = [], [], set()
    plural = "cells" if kind == "cell" else "nuclei"
    id_col, uid_col, boundary_col = f"{kind}_id", f"{kind}_uid", f"{kind}_boundary"
    for file in files:
        prefix = file.name.removesuffix(f"_{plural}.parquet")
        fov = re.sub(r"^boost_dapi_", "", prefix)
        boundary_file = res_dir / f"{prefix}_{kind}_boundaries.parquet"
        if (allowed_fovs is not None and fov not in allowed_fovs) or not boundary_file.exists():
            continue
        data, bounds = pd.read_parquet(file), pd.read_parquet(boundary_file)
        data["fov"], bounds["fov"] = fov, fov
        objects.append(data)
        boundaries.append(bounds)
        valid_fovs.add(fov)
    if not objects:
        raise RuntimeError(f"No valid {kind} tiles found.")
    data, bounds = pd.concat(objects, ignore_index=True), pd.concat(boundaries, ignore_index=True)
    missing = {id_col, "centroid_x", "centroid_y"} - set(data.columns)
    if missing:
        raise ValueError(f"{kind} feature files are missing columns: {sorted(missing)}")
    if not {id_col, boundary_col}.issubset(bounds.columns):
        raise ValueError(f"{kind} boundary files are missing required columns.")
    x_col, y_col = ("cell_centroid_x", "cell_centroid_y") if kind == "cell" else ("centroid_x", "centroid_y")
    if kind == "cell":
        data = data.rename(columns={"centroid_x": x_col, "centroid_y": y_col})
    for frame in (data, bounds):
        frame[id_col] = frame[id_col].astype(int)
        frame[uid_col] = frame["fov"] + "_" + frame[id_col].astype(str)
    data = data.merge(bounds[[uid_col, boundary_col]], on=uid_col, how="left")
    if data[boundary_col].isna().any():
        raise RuntimeError(f"{data[boundary_col].isna().sum()} {plural} are missing boundaries.")
    offsets = data["fov"].apply(parse_coords)
    data["x_offset"], data["y_offset"] = [xy[0] for xy in offsets], [xy[1] for xy in offsets]
    data["global_x"], data["global_y"] = data[x_col] + data["x_offset"], data[y_col] + data["y_offset"]
    data[f"{boundary_col}_global"] = [
        shift_boundary(coords, dx, dy) for coords, dx, dy in zip(data[boundary_col], data["x_offset"], data["y_offset"])
    ]
    x, y = data[x_col], data[y_col]
    keep = (x > margin) & (x < tile_size - margin) & (y > margin) & (y < tile_size - margin)
    return data.loc[keep].copy(), valid_fovs

def main(dataset_path, tile_size=1024, overlap=100):
    if tile_size <= 0 or not 0 <= overlap < tile_size:
        raise ValueError("Tile size must be positive; overlap must be >= 0 and smaller than tile size.")
    path = Path(dataset_path)
    res_dir = path / "mesmer_results"
    if not res_dir.is_dir():
        raise FileNotFoundError(f"mesmer_results not found: {res_dir}")
    cell_output, nucleus_output = path / "stitched_cells.parquet", path / "stitched_nuclei.parquet"
    if cell_output.exists() and nucleus_output.exists():
        return
    cell_files, nucleus_files = sorted(res_dir.glob("*_cells.parquet")), sorted(res_dir.glob("*_nuclei.parquet"))
    if not cell_files or not nucleus_files:
        raise FileNotFoundError(f"Cell or nucleus feature Parquet files are missing: {res_dir}")
    cells, valid = stitch_objects(res_dir, cell_files, "cell", tile_size, overlap // 2)
    nuclei, _ = stitch_objects(res_dir, nucleus_files, "nucleus", tile_size, overlap // 2, valid)
    cells.to_parquet(cell_output, index=False)
    nuclei.to_parquet(nucleus_output, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stitch cell and nuclear features and boundaries.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--tile_size", type=int, default=1024)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    main(args.dataset_path, args.tile_size, args.overlap)
