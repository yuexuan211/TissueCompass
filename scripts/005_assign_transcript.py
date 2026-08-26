#!/usr/bin/env python

import argparse
from collections import defaultdict
from pathlib import Path
import warnings
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import Polygon, box

warnings.filterwarnings("default")
# =========================================================
# FIX CELL BOUNDARY
# =========================================================
def fast_fix(x):
    if x is None:
        return None

    try:
        arr = np.asarray(x)

        if arr.dtype == object:
            try:
                arr = np.vstack(arr)
            except Exception:
                return None

        if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
            return None

        return np.round(
            arr.astype(np.float64),
            6,
        )
    except Exception:
        return None

# =========================================================
# CREATE CELL POLYGON
# =========================================================
def make_cell_polygon(coords):
    if coords is None:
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
# PREPARE CELL DATA
# =========================================================
def load_cells(seg_path):
    cell_columns = [
        "cell_uid",
        "cell_boundary_global",
        "global_x",
        "global_y",
    ]

    cells = pd.read_parquet(
        seg_path,
        columns=cell_columns,
    )

    cells = cells[
        cells["cell_boundary_global"].notna()
    ].copy()

    if len(cells) == 0:
        raise RuntimeError(
            f"No cells with boundaries in {seg_path}"
        )

    coords = cells[
        "cell_boundary_global"
    ].map(fast_fix)

    valid_coords = coords.notna()

    cells = cells[
        valid_coords
    ].copy()

    coords = coords[
        valid_coords
    ]

    if len(cells) == 0:
        raise RuntimeError(
            f"No valid cell boundaries in {seg_path}"
        )

    cells["geometry"] = [
        make_cell_polygon(c)
        for c in coords
    ]

    cells = cells[
        cells["geometry"].notna()
    ].copy()

    if len(cells) == 0:
        raise RuntimeError(
            f"No valid cell polygons in {seg_path}"
        )

    gdf_cells = gpd.GeoDataFrame(
        cells[
            [
                "cell_uid",
                "geometry",
                "global_x",
                "global_y",
            ]
        ],
        geometry="geometry",
    )

    gdf_cells = gdf_cells.reset_index(
        drop=False
    )

    return gdf_cells

# =========================================================
# BUILD GLOBAL SPATIAL TILES
# =========================================================
def build_global_tiles(
    gdf_cells,
    tile_size,
    seg_path,
):
    minx, miny, maxx, maxy = (
        gdf_cells.total_bounds
    )

    if not np.isfinite(
        [minx, miny, maxx, maxy]
    ).all():
        raise RuntimeError(
            f"Invalid segmentation bounds in {seg_path}"
        )

    tiles = [
        box(
            x,
            y,
            x + tile_size,
            y + tile_size,
        )
        for x in np.arange(
            minx,
            maxx,
            tile_size,
        )
        for y in np.arange(
            miny,
            maxy,
            tile_size,
        )
    ]

    if len(tiles) == 0:
        raise RuntimeError(
            f"No spatial tiles generated for {seg_path.parent}"
        )

    return tiles

# =========================================================
# RESOLVE TRANSCRIPTS MATCHING MULTIPLE CELLS
# =========================================================
def resolve_duplicate_transcripts(
    joined,
    cells_tile,
):
    dup_counts = joined.index.value_counts()

    dup_idx = dup_counts[
        dup_counts > 1
    ].index

    if len(dup_idx) == 0:
        return joined

    joined = (
        joined
        .reset_index()
        .rename(columns={"index": "tx_id"})
    )

    dup_mask = joined[
        "tx_id"
    ].isin(dup_idx)

    if not dup_mask.any():
        return joined

    px = (
        joined.loc[
            dup_mask,
            "geometry",
        ]
        .x
        .to_numpy()
    )

    py = (
        joined.loc[
            dup_mask,
            "geometry",
        ]
        .y
        .to_numpy()
    )

    cell_indices = (
        joined.loc[
            dup_mask,
            "index_right",
        ]
        .to_numpy()
    )

    try:
        centroids = cells_tile.loc[
            cell_indices,
            [
                "global_x",
                "global_y",
            ],
        ].to_numpy()
    except KeyError as e:
        raise RuntimeError(
            "Could not map spatial-join index_right "
            "back to cell centroids."
        ) from e

    cx = centroids[:, 0]
    cy = centroids[:, 1]

    joined.loc[
        dup_mask,
        "centroid_dist",
    ] = np.sqrt(
        (px - cx) ** 2
        + (py - cy) ** 2
    )

    joined = (
        joined
        .sort_values(
            [
                "tx_id",
                "centroid_dist",
            ]
        )
        .drop_duplicates(
            subset="tx_id",
            keep="first",
        )
    )

    return joined

# =========================================================
# PROCESS ONE GLOBAL TILE
# =========================================================
def process_global_tile(
    pq_file,
    global_tid,
    tile,
    gdf_cells,
    cell_sindex,
    pixel_size,
    chunk_size,
    out_path,
):
    if out_path.exists():
        return

    cell_idx = list(
        cell_sindex.query(
            tile,
            predicate="intersects",
        )
    )

    if len(cell_idx) == 0:
        return

    cells_tile = gdf_cells.iloc[
        cell_idx
    ].copy()

    counts = defaultdict(int)

    for batch in pq_file.iter_batches(
        batch_size=chunk_size
    ):
        tx = batch.to_pandas()

        required_tx_columns = {
            "x_location",
            "y_location",
            "feature_name",
        }

        missing = (
            required_tx_columns
            - set(tx.columns)
        )

        if missing:
            raise ValueError(
                f"Transcript parquet is missing "
                f"columns: {sorted(missing)}"
            )

        tx["x_pixel"] = (
            tx["x_location"]
            / pixel_size
        )

        tx["y_pixel"] = (
            tx["y_location"]
            / pixel_size
        )

        mask = (
            (tx["x_pixel"] >= tile.bounds[0])
            & (tx["x_pixel"] < tile.bounds[2])
            & (tx["y_pixel"] >= tile.bounds[1])
            & (tx["y_pixel"] < tile.bounds[3])
        )

        tx = tx[mask]

        if tx.empty:
            continue

        gdf_tx = gpd.GeoDataFrame(
            tx[
                ["feature_name"]
            ],
            geometry=gpd.points_from_xy(
                tx["x_pixel"],
                tx["y_pixel"],
            ),
        )

        joined = gpd.sjoin(
            gdf_tx,
            cells_tile,
            how="inner",
            predicate="intersects",
        )

        if joined.empty:
            continue

        joined = resolve_duplicate_transcripts(
            joined,
            cells_tile,
        )

        if joined.empty:
            continue

        grp = joined.value_counts(
            [
                "cell_uid",
                "feature_name",
            ]
        )

        for (
            cell_uid,
            gene,
        ), count in grp.items():
            counts[
                (cell_uid, gene)
            ] += int(count)

    if len(counts) == 0:
        return

    df_out = pd.DataFrame(
        [
            (
                cell_uid,
                gene,
                count,
            )
            for (
                cell_uid,
                gene,
            ), count in counts.items()
        ],
        columns=[
            "cell_uid",
            "gene",
            "count",
        ],
    )

    df_out.to_parquet(
        out_path,
        index=False,
    )

    if not out_path.exists():
        raise RuntimeError(
            f"Output was not created: {out_path}"
        )

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(
    dataset_path,
    pixel_size,
    tile_size,
    chunk_size,
    out_dir_name,
    task_idx,
    n_jobs,
):
    dataset_path = Path(
        dataset_path
    )

    tx_files = sorted(
        dataset_path.glob(
            "*transcripts.parquet"
        )
    )

    if len(tx_files) == 0:
        raise FileNotFoundError(
            f"No *transcripts.parquet found in "
            f"{dataset_path}"
        )

    if len(tx_files) > 1:
        raise RuntimeError(
            f"Multiple transcript parquet files found in "
            f"{dataset_path}: "
            f"{[x.name for x in tx_files]}"
        )

    raw_tx_path = tx_files[0]

    out_dir = (
        dataset_path / out_dir_name
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    seg_path = (
        dataset_path
        / "stitched_cells.parquet"
    )

    if not seg_path.exists():
        raise FileNotFoundError(
            f"Missing cell segmentation: {seg_path}"
        )

    gdf_cells = load_cells(
        seg_path
    )

    cell_sindex = gdf_cells.sindex

    tiles = build_global_tiles(
        gdf_cells,
        tile_size,
        seg_path,
    )

    tile_indices = np.array_split(
        np.arange(len(tiles)),
        n_jobs,
    )

    my_indices = tile_indices[
        task_idx
    ]

    if len(my_indices) == 0:
        return

    pq_file = pq.ParquetFile(
        raw_tx_path
    )

    for idx in my_indices:
        global_tid = int(idx)
        tile = tiles[global_tid]

        out_path = (
            out_dir
            / f"tile_{global_tid}.parquet"
        )

        process_global_tile(
            pq_file=pq_file,
            global_tid=global_tid,
            tile=tile,
            gdf_cells=gdf_cells,
            cell_sindex=cell_sindex,
            pixel_size=pixel_size,
            chunk_size=chunk_size,
            out_path=out_path,
        )

# =========================================================
# MAIN
# =========================================================
def main(
    manifest_path,
    array_index,
    n_jobs,
    pixel_size,
    tile_size,
    chunk_size,
    out_dir_name,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    if n_jobs < 1:
        raise ValueError(
            "--n_jobs must be >= 1"
        )

    if pixel_size <= 0:
        raise ValueError(
            "--pixel_size must be > 0"
        )

    if tile_size <= 0:
        raise ValueError(
            "--tile_size must be > 0"
        )

    if chunk_size <= 0:
        raise ValueError(
            "--chunk_size must be > 0"
        )

    manifest = load_manifest(
        manifest_path
    )

    global_job_index = (
        array_index - 1
    )

    dataset_idx = (
        global_job_index // n_jobs
    )

    task_idx = (
        global_job_index % n_jobs
    )

    if dataset_idx >= len(manifest):
        raise IndexError(
            f"Array index {array_index} maps to "
            f"dataset index {dataset_idx}, but manifest "
            f"contains only {len(manifest)} datasets."
        )

    sample_id = str(
        manifest.iloc[
            dataset_idx
        ]["sample_id"]
    )

    dataset_path = Path(
        str(
            manifest.iloc[
                dataset_idx
            ]["path"]
        )
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset directory for "
            f"'{sample_id}' does not exist: "
            f"{dataset_path}"
        )

    process_dataset(
        dataset_path=dataset_path,
        pixel_size=pixel_size,
        tile_size=tile_size,
        chunk_size=chunk_size,
        out_dir_name=out_dir_name,
        task_idx=task_idx,
        n_jobs=n_jobs,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign transcripts to segmented cells and generate cell × gene counts using parallel LSF array jobs.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based global LSF array index, typically $LSB_JOBINDEX.")
    parser.add_argument("--n_jobs", type=int, default=50, help="Number of LSF jobs assigned to each dataset. Default: 50.")
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns/pixel used to convert transcript coordinates to pixel coordinates. Default: 0.2125.")
    parser.add_argument("--tile_size", type=int, default=1000, help="Global spatial tile size in pixels. Default: 1000.")
    parser.add_argument("--chunk_size", type=int, default=1_000_000, help="Number of transcript rows read per Parquet batch. Default: 1000000.")
    parser.add_argument("--out_dir_name", default="tile_counts", help="Output directory inside each dataset. Default: tile_counts.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
        pixel_size=args.pixel_size,
        tile_size=args.tile_size,
        chunk_size=args.chunk_size,
        out_dir_name=args.out_dir_name,
    )