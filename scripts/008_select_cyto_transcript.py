#!/usr/bin/env python
import argparse
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

def make_polygon(coords):
    try:
        if coords is None or len(coords) < 3:
            return None
        polygon = Polygon(coords)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        return None if polygon.is_empty else polygon
    except Exception:
        return None

def load_table(file, required):
    if not file.is_file():
        raise FileNotFoundError(f"Missing input: {file}")
    table = pd.read_parquet(file)
    if table.empty:
        raise ValueError(f"Input file is empty: {file}")
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns in {file.name}: {sorted(missing)}")
    return table

def spatial_assign(points, objects, id_col, boundary_col):
    objects = objects.copy()
    objects["geometry"] = objects[boundary_col].apply(make_polygon)
    objects = objects[objects["geometry"].notna()].copy()
    if objects.empty:
        raise ValueError(f"No valid polygons: {boundary_col}")
    polygons = gpd.GeoDataFrame(objects[[id_col, "geometry"]], geometry="geometry", crs=None)
    joined = gpd.sjoin(points[["tx_index", "geometry"]], polygons, how="left", predicate="within")
    assigned = joined.drop_duplicates("tx_index", keep="first").set_index("tx_index")[id_col]
    return assigned, objects

def process_dataset(dataset_path, pixel_size=0.2125):
    if not np.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("Pixel size must be finite and positive.")
    path = Path(dataset_path)
    cells = load_table(path / "stitched_cells.parquet", ["cell_uid", "cell_boundary_global"])
    nuclei = load_table(path / "stitched_nuclei.parquet", ["nucleus_id", "nucleus_boundary_global"])
    tx = load_table(path / "filtered_transcripts.parquet", ["x_location", "y_location", "feature_name"])
    tx = tx.reset_index(drop=True)
    tx["x"], tx["y"] = tx["x_location"] / pixel_size, tx["y_location"] / pixel_size
    if not np.isfinite(tx[["x", "y"]].to_numpy()).all():
        raise ValueError("Transcript coordinates contain NaN or Inf.")
    tx["tx_index"] = tx.index
    points = gpd.GeoDataFrame(tx, geometry=gpd.points_from_xy(tx["x"], tx["y"]), crs=None)
    cell_ids, cells = spatial_assign(points, cells, "cell_uid", "cell_boundary_global")
    nucleus_ids, _ = spatial_assign(points, nuclei, "nucleus_id", "nucleus_boundary_global")
    points["cell_uid"] = points["tx_index"].map(cell_ids)
    points["nucleus_id"] = points["tx_index"].map(nucleus_ids)
    cyto = points.loc[points["cell_uid"].notna() & points["nucleus_id"].isna()].copy()
    if cyto.empty:
        raise RuntimeError(f"No cytoplasmic transcripts found: {path}")
    metadata = ["cell_uid", "global_x", "global_y", "fov", "cell_area", "eccentricity",
                "major_minor_axis_ratio", "perimeter", "cell_boundary_global"]
    metadata = [col for col in metadata if col in cells.columns]
    # Select transcript columns before merging to avoid collisions with source annotations.
    final = pd.DataFrame(cyto[["feature_name", "x", "y", "cell_uid"]]).merge(
        cells[metadata].drop_duplicates("cell_uid"), on="cell_uid", how="left")
    final = final.rename(columns={"x": "x_location", "y": "y_location"})
    final.to_parquet(path / "math.parquet", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract cytoplasmic transcripts.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns per pixel.")
    args = parser.parse_args()
    process_dataset(args.dataset_path, args.pixel_size)