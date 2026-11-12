#!/usr/bin/env python
import argparse
from collections import defaultdict
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import Polygon, box

def make_cell_polygon(coords):
    if coords is None:
        return None
    try:
        arr = np.asarray(coords)
        if arr.dtype == object:
            arr = np.vstack(arr)
        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
            return None
        polygon = Polygon(np.round(arr.astype(np.float64), 6))
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        return None if polygon.is_empty else polygon
    except Exception:
        return None

def load_cells(seg_path):
    columns = ["cell_uid", "cell_boundary_global", "global_x", "global_y"]
    cells = pd.read_parquet(seg_path, columns=columns)
    cells = cells[cells["cell_boundary_global"].notna()].copy()
    cells["geometry"] = cells["cell_boundary_global"].map(make_cell_polygon)
    cells = cells[cells["geometry"].notna()].reset_index(drop=True)
    if cells.empty:
        raise RuntimeError(f"No valid cell polygons: {seg_path}")
    cells["_cell_row_id"] = np.arange(len(cells), dtype=np.int64)
    return gpd.GeoDataFrame(cells.drop(columns="cell_boundary_global"), geometry="geometry")

def resolve_duplicates(joined):
    if joined.empty or not joined.index.duplicated().any():
        return joined
    joined = joined.rename_axis("tx_id").reset_index()
    dx = joined.geometry.x.to_numpy() - joined["global_x"].to_numpy()
    dy = joined.geometry.y.to_numpy() - joined["global_y"].to_numpy()
    joined["centroid_dist"] = np.sqrt(dx**2 + dy**2)
    return joined.sort_values(["tx_id", "centroid_dist"]).drop_duplicates("tx_id")

def process_tile(pq_file, tile, cells, cell_sindex, pixel_size, chunk_size, output):
    if output.exists():
        return
    indices = list(cell_sindex.query(tile, predicate="intersects"))
    if not indices:
        return
    cells_tile, counts = cells.iloc[indices].copy(), defaultdict(int)
    minx, miny, maxx, maxy = tile.bounds
    for batch in pq_file.iter_batches(batch_size=chunk_size, columns=["x_location", "y_location", "feature_name"]):
        tx = batch.to_pandas().reset_index(drop=True)
        x, y = tx["x_location"] / pixel_size, tx["y_location"] / pixel_size
        mask = (x >= minx) & (x < maxx) & (y >= miny) & (y < maxy)
        if not mask.any():
            continue
        points = gpd.GeoDataFrame(tx.loc[mask, ["feature_name"]], geometry=gpd.points_from_xy(x[mask], y[mask]))
        joined = resolve_duplicates(gpd.sjoin(points, cells_tile, how="inner", predicate="intersects"))
        if joined.empty:
            continue
        for key, count in joined.value_counts(["cell_uid", "feature_name"]).items():
            counts[key] += int(count)
    if counts:
        rows = [(uid, gene, count) for (uid, gene), count in counts.items()]
        pd.DataFrame(rows, columns=["cell_uid", "gene", "count"]).to_parquet(output, index=False)

def main(dataset_path, sample_id, pixel_size=0.2125, tile_size=1000, chunk_size=1_000_000, out_dir_name="tile_counts"):
    if not np.isfinite(pixel_size) or pixel_size <= 0 or tile_size <= 0 or chunk_size <= 0:
        raise ValueError("Pixel size, tile size, and chunk size must be positive.")
    path = Path(dataset_path)
    seg_path, tx_path = path / "stitched_cells.parquet", path / f"{sample_id}_transcripts.parquet"
    for file in (seg_path, tx_path):
        if not file.is_file():
            raise FileNotFoundError(f"Missing input: {file}")
    cells = load_cells(seg_path)
    cell_sindex = cells.sindex
    minx, miny, maxx, maxy = cells.total_bounds
    if not np.isfinite([minx, miny, maxx, maxy]).all():
        raise ValueError("Cell segmentation bounds are not finite.")
    tiles = [box(x, y, x + tile_size, y + tile_size)
             for x in np.arange(minx, maxx, tile_size) for y in np.arange(miny, maxy, tile_size)]
    if not tiles:
        raise RuntimeError("No spatial tiles generated.")
    output_dir = path / out_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with pq.ParquetFile(tx_path) as pq_file:
        missing = {"x_location", "y_location", "feature_name"} - set(pq_file.schema_arrow.names)
        if missing:
            raise ValueError(f"Transcript file is missing columns: {sorted(missing)}")
        for idx, tile in enumerate(tiles):
            process_tile(pq_file, tile, cells, cell_sindex, pixel_size, chunk_size, output_dir / f"tile_{idx}.parquet")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign transcripts to segmented cells.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--sample_id", required=True, help="Prefix of <sample_id>_transcripts.parquet.")
    parser.add_argument("--pixel_size", type=float, default=0.2125)
    parser.add_argument("--tile_size", type=int, default=1000)
    parser.add_argument("--chunk_size", type=int, default=1_000_000)
    parser.add_argument("--out_dir_name", default="tile_counts")
    args = parser.parse_args()
    main(args.dataset_path, args.sample_id, args.pixel_size, args.tile_size, args.chunk_size, args.out_dir_name)