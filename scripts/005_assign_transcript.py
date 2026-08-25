#!/usr/bin/env python

import argparse
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from shapely.geometry import Polygon, box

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
# PROCESS ONE DATASET
# =========================================================
def process_dataset(
    dataset_path,
    pixel_size,
    tile_size,
    chunk_size,
    out_dir_name,
):
    dataset_path = Path(dataset_path)

    # =====================================================
    # FIND TRANSCRIPT FILE
    # =====================================================
    tx_files = sorted(
        dataset_path.glob("*transcripts.parquet")
    )

    if len(tx_files) == 0:
        raise FileNotFoundError(
            f"No *transcripts.parquet found in {dataset_path}"
        )

    if len(tx_files) > 1:
        raise RuntimeError(
            f"Multiple transcript parquet files found in "
            f"{dataset_path}: {[x.name for x in tx_files]}"
        )

    raw_tx_path = tx_files[0]

    # =====================================================
    # OUTPUT DIRECTORY
    # =====================================================
    out_dir = (
        dataset_path / out_dir_name
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =====================================================
    # CELL SEGMENTATION
    # =====================================================
    seg_path = (
        dataset_path / "stitched_cells.parquet"
    )

    if not seg_path.exists():
        raise FileNotFoundError(
            f"Missing cell segmentation: {seg_path}"
        )

    # =====================================================
    # LOAD CELL DATA
    # =====================================================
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

    # =====================================================
    # CONVERT BOUNDARIES
    # =====================================================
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

    # =====================================================
    # CREATE POLYGONS
    # =====================================================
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

    # =====================================================
    # CREATE GEODATAFRAME
    # =====================================================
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

    # Keep the original index because gpd.sjoin uses it
    # as index_right.
    gdf_cells = gdf_cells.reset_index(
        drop=False
    )

    cell_sindex = gdf_cells.sindex

    del cells
    del coords

    # =====================================================
    # BUILD GLOBAL SPATIAL TILES
    # =====================================================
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
            f"No spatial tiles generated for {dataset_path}"
        )

    # =====================================================
    # OPEN TRANSCRIPT PARQUET
    # =====================================================
    pq_file = pq.ParquetFile(
        raw_tx_path
    )

    # =====================================================
    # PROCESS ALL GLOBAL TILES
    # =====================================================
    for global_tid, tile in enumerate(
        tiles
    ):
        out_path = (
            out_dir
            / f"tile_{global_tid}.parquet"
        )

        if out_path.exists():
            continue

        # -------------------------------------------------
        # FIND CELLS INTERSECTING TILE
        # -------------------------------------------------
        cell_idx = list(
            cell_sindex.query(
                tile,
                predicate="intersects",
            )
        )

        if len(cell_idx) == 0:
            continue

        cells_tile = gdf_cells.iloc[
            cell_idx
        ].copy()

        counts = defaultdict(int)

        # -------------------------------------------------
        # READ TRANSCRIPTS IN CHUNKS
        # -------------------------------------------------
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

            # ---------------------------------------------
            # UM -> PIXEL COORDINATES
            # ---------------------------------------------
            tx["x_pixel"] = (
                tx["x_location"]
                / pixel_size
            )

            tx["y_pixel"] = (
                tx["y_location"]
                / pixel_size
            )

            # ---------------------------------------------
            # KEEP TRANSCRIPTS INSIDE TILE
            # ---------------------------------------------
            mask = (
                (tx["x_pixel"] >= tile.bounds[0])
                & (tx["x_pixel"] < tile.bounds[2])
                & (tx["y_pixel"] >= tile.bounds[1])
                & (tx["y_pixel"] < tile.bounds[3])
            )

            tx = tx[mask]

            if tx.empty:
                continue

            # ---------------------------------------------
            # CREATE TRANSCRIPT POINTS
            # ---------------------------------------------
            gdf_tx = gpd.GeoDataFrame(
                tx[
                    ["feature_name"]
                ],
                geometry=gpd.points_from_xy(
                    tx["x_pixel"],
                    tx["y_pixel"],
                ),
            )

            # ---------------------------------------------
            # TRANSCRIPT -> CELL
            # ---------------------------------------------
            joined = gpd.sjoin(
                gdf_tx,
                cells_tile,
                how="inner",
                predicate="intersects",
            )

            if joined.empty:
                continue

            # ---------------------------------------------
            # HANDLE TRANSCRIPTS IN MULTIPLE CELLS
            # ---------------------------------------------
            joined = resolve_duplicate_transcripts(
                joined,
                cells_tile,
            )

            if joined.empty:
                continue

            # ---------------------------------------------
            # COUNT CELL × GENE
            # ---------------------------------------------
            grp = joined.value_counts(
                ["cell_uid", "feature_name"]
            )

            for (
                cell_uid,
                gene,
            ), count in grp.items():
                counts[
                    (cell_uid, gene)
                ] += int(count)

        # -------------------------------------------------
        # SAVE TILE COUNTS
        # -------------------------------------------------
        if len(counts) == 0:
            continue

        df_out = pd.DataFrame(
            [
                (cell_uid, gene, count)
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

    # -----------------------------------------------------
    # TRANSCRIPT COORDINATES
    # -----------------------------------------------------
    px = (
        joined.loc[
            dup_mask,
            "geometry",
        ].x.to_numpy()
    )

    py = (
        joined.loc[
            dup_mask,
            "geometry",
        ].y.to_numpy()
    )

    # -----------------------------------------------------
    # CELL INDICES
    # -----------------------------------------------------
    cell_indices = (
        joined.loc[
            dup_mask,
            "index_right",
        ].to_numpy()
    )

    # -----------------------------------------------------
    # CELL CENTROIDS
    # -----------------------------------------------------
    try:
        centroids = cells_tile.loc[
            cell_indices,
            ["global_x", "global_y"],
        ].to_numpy()
    except KeyError as e:
        raise RuntimeError(
            "Could not map spatial-join index_right "
            "back to cell centroids."
        ) from e

    cx = centroids[:, 0]
    cy = centroids[:, 1]

    # -----------------------------------------------------
    # DISTANCE TO CELL CENTROID
    # -----------------------------------------------------
    joined.loc[
        dup_mask,
        "centroid_dist",
    ] = np.sqrt(
        (px - cx) ** 2
        + (py - cy) ** 2
    )

    # -----------------------------------------------------
    # KEEP CLOSEST CELL
    # -----------------------------------------------------
    joined = (
        joined
        .sort_values(
            ["tx_id", "centroid_dist"]
        )
        .drop_duplicates(
            subset="tx_id",
            keep="first",
        )
    )

    return joined

# =========================================================
# MAIN
# =========================================================
def main(
    manifest_path,
    array_index,
    pixel_size,
    tile_size,
    chunk_size,
    out_dir_name,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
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

    job_idx = array_index - 1

    if job_idx >= len(manifest):
        raise IndexError(
            f"Array index {array_index} exceeds "
            f"manifest entries ({len(manifest)})"
        )

    row = manifest.iloc[
        job_idx
    ]

    sample_id = str(
        row["sample_id"]
    )

    dataset_path = Path(
        str(row["path"])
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
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Assign transcripts to segmented cells and generate cell × gene counts using a TSV dataset manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    parser.add_argument("--pixel_size", type=float, default=0.2125, help="Microns/pixel used to convert transcript coordinates to pixel coordinates. Default: 0.2125.")
    parser.add_argument("--tile_size", type=int, default=1000, help="Global spatial tile size in pixels. Default: 1000.")
    parser.add_argument("--chunk_size", type=int, default=1_000_000, help="Number of transcript rows read per Parquet batch. Default: 1000000.")
    parser.add_argument("--out_dir_name", default="tile_counts", help="Output directory inside each dataset. Default: tile_counts.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        array_index=args.array_index,
        pixel_size=args.pixel_size,
        tile_size=args.tile_size,
        chunk_size=args.chunk_size,
        out_dir_name=args.out_dir_name,
    )