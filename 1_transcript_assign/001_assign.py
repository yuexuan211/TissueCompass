#!/usr/bin/env python
import argparse
import os
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import geopandas as gpd
from shapely.geometry import Polygon, box

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# =========================================================
# FIX CELL BOUNDARY
# =========================================================
def fast_fix(
    x,
):

    if x is None:
        return None

    try:
        arr = np.asarray(x)
        if arr.dtype == object:
            try:
                arr = np.vstack(arr)

            except Exception:
                return None

        if arr.ndim != 2:
            return None

        if arr.shape[1] != 2:
            return None

        if arr.shape[0] < 3:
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
def make_cell_polygon(
    coords,
):

    if coords is None:
        return None

    try:
        polygon = Polygon(
            coords
        )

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
# PROCESS ONE GSM
# =========================================================
def process_gsm(
    root_dir,
    gsm,
    tile_split,
    pixel_size,
    tile_size,
    chunk_size,
    n_splits,
    out_dir_name,
):

    gsm_dir = os.path.join(
        root_dir,
        gsm,
    )

    # =====================================================
    # FIND TRANSCRIPT FILE
    # =====================================================
    tx_files = sorted(
        [
            f
            for f in os.listdir(gsm_dir)
            if f.endswith(
                "transcripts.parquet"
            )
        ]
    )

    if len(tx_files) == 0:
        print(
            f"[ERROR] No transcripts.parquet "
            f"file in {gsm}",
            flush=True,
        )
        return

    raw_tx_path = os.path.join(
        gsm_dir,
        tx_files[0],
    )


    # =====================================================
    # OUTPUT DIRECTORY
    # =====================================================
    out_dir = os.path.join(
        gsm_dir,
        out_dir_name,
    )

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    # =====================================================
    # CELL SEGMENTATION
    # =====================================================
    seg_path = os.path.join(
        gsm_dir,
        "stitched_cells.parquet",
    )

    if not os.path.exists(seg_path):
        print(
            f"[ERROR] Missing cell segmentation: "
            f"{seg_path}",
            flush=True,
        )
        return

    # =====================================================
    # LOAD ONLY REQUIRED CELL COLUMNS
    # =====================================================
    cell_columns = [
        "cell_uid",
        "cell_boundary_global",
        "global_x",
        "global_y",
    ]

    try:
        cells = pd.read_parquet(
            seg_path,
            columns=cell_columns,
        )

    except Exception as e:
        print(
            f"[ERROR] Failed to load segmentation: "
            f"{e}",
            flush=True,
        )
        return

    # =====================================================
    # REMOVE MISSING BOUNDARIES
    # =====================================================
    cells = cells[
        cells[
            "cell_boundary_global"
        ].notna()
    ].copy()

    if len(cells) == 0:
        print(
            "[ERROR] No cells with boundaries",
            flush=True,
        )
        return

    # =====================================================
    # CONVERT BOUNDARIES
    # =====================================================
    coords = cells[
        "cell_boundary_global"
    ].map(
        fast_fix
    )

    # =====================================================
    # REMOVE INVALID COORDINATES
    # =====================================================
    valid_coords = coords.notna()

    cells = cells[
        valid_coords
    ].copy()

    coords = coords[
        valid_coords
    ]

    if len(cells) == 0:
        print(
            "[ERROR] No valid cell boundaries",
            flush=True,
        )
        return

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
        print(
            "[ERROR] No valid cell polygons",
            flush=True,
        )
        return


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

    cell_sindex = (
        gdf_cells.sindex
    )

    # =====================================================
    # RELEASE MEMORY
    # =====================================================
    del cells
    del coords

    # =====================================================
    # BUILD GLOBAL TILES
    # =====================================================
    minx, miny, maxx, maxy = (
        gdf_cells.total_bounds
    )

    if np.isnan(minx):
        print(
            "[ERROR] Invalid segmentation bounds",
            flush=True,
        )
        return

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

    # =====================================================
    # SPLIT TILES ACROSS ARRAY JOBS
    # =====================================================
    tiles_per_job = int(
        np.ceil(
            len(tiles) / n_splits
        )
    )

    start = (
        tile_split
        * tiles_per_job
    )

    end = min(
        start + tiles_per_job,
        len(tiles),
    )

    tiles = tiles[
        start:end
    ]

    if len(tiles) == 0:
        print(
            "[EXIT] No tiles for this job",
            flush=True,
        )
        return

    # =====================================================
    # OPEN TRANSCRIPT PARQUET
    # =====================================================
    try:
        pq_file = pq.ParquetFile(
            raw_tx_path
        )

    except Exception as e:
        print(
            f"[ERROR] Cannot open transcript file: "
            f"{e}",
            flush=True,
        )
        return

    # =====================================================
    # PROCESS EACH TILE
    # =====================================================
    for tid, tile in enumerate(
        tiles
    ):

        global_tid = (
            start + tid
        )

        # =================================================
        # FIND CELLS INTERSECTING TILE
        # =================================================
        cell_idx = list(
            cell_sindex.query(
                tile,
                predicate="intersects",
            )
        )

        if len(cell_idx) == 0:
            print(
                "  [INFO] No cells",
                flush=True,
            )
            continue

        cells_tile = (
            gdf_cells.iloc[
                cell_idx
            ]
        )

        counts = defaultdict(
            int
        )

        # =================================================
        # READ TRANSCRIPTS IN CHUNKS
        # =================================================
        for batch in pq_file.iter_batches(
            batch_size=chunk_size
        ):

            try:
                tx = batch.to_pandas()

            except Exception as e:
                print(
                    f"  [ERROR] Batch conversion: "
                    f"{e}",
                    flush=True,
                )
                continue

            # =================================================
            # CONVERT TRANSCRIPT COORDINATES
            # =================================================
            tx["x_pixel"] = (
                tx["x_location"]
                / pixel_size
            )

            tx["y_pixel"] = (
                tx["y_location"]
                / pixel_size
            )

            # =================================================
            # KEEP TRANSCRIPTS INSIDE TILE
            # =================================================
            mask = (
                (
                    tx["x_pixel"]
                    >= tile.bounds[0]
                )
                & (
                    tx["x_pixel"]
                    < tile.bounds[2]
                )
                & (
                    tx["y_pixel"]
                    >= tile.bounds[1]
                )
                & (
                    tx["y_pixel"]
                    < tile.bounds[3]
                )
            )

            tx = tx[
                mask
            ]

            if tx.empty:
                continue

            # =================================================
            # CREATE TRANSCRIPT POINTS
            # =================================================
            gdf_tx = gpd.GeoDataFrame(
                tx[
                    ["feature_name"]
                ],
                geometry=gpd.points_from_xy(
                    tx["x_pixel"],
                    tx["y_pixel"],
                ),
            )

            # =================================================
            # TRANSCRIPT → CELL SPATIAL JOIN
            # =================================================
            joined = gpd.sjoin(
                gdf_tx,
                cells_tile,
                how="inner",
                predicate="intersects",
            )

            if joined.empty:
                continue

            # =================================================
            # HANDLE TRANSCRIPTS MATCHING
            # MULTIPLE CELL POLYGONS
            # =================================================
            dup_counts = (
                joined.index
                .value_counts()
            )

            dup_idx = (
                dup_counts[
                    dup_counts > 1
                ].index
            )

            if len(dup_idx) > 0:
                joined = (
                    joined
                    .reset_index()
                    .rename(
                        columns={
                            "index": "tx_id"
                        }
                    )
                )

                dup_mask = (
                    joined[
                        "tx_id"
                    ].isin(
                        dup_idx
                    )
                )

                # ---------------------------------------------
                # CELL CENTROIDS
                # ---------------------------------------------
                cx = (
                    cells_tile.loc[
                        joined.loc[
                            dup_mask,
                            "index_right",
                        ],
                        "global_x",
                    ].values
                )

                cy = (
                    cells_tile.loc[
                        joined.loc[
                            dup_mask,
                            "index_right",
                        ],
                        "global_y",
                    ].values
                )

                # ---------------------------------------------
                # TRANSCRIPT COORDINATES
                # ---------------------------------------------
                px = (
                    joined.loc[
                        dup_mask,
                        "geometry",
                    ].x.values
                )

                py = (
                    joined.loc[
                        dup_mask,
                        "geometry",
                    ].y.values
                )

                # ---------------------------------------------
                # DISTANCE TO CELL CENTROID
                # ---------------------------------------------
                joined.loc[
                    dup_mask,
                    "centroid_dist",
                ] = np.sqrt(
                    (
                        px - cx
                    ) ** 2
                    + (
                        py - cy
                    ) ** 2
                )

                # ---------------------------------------------
                # KEEP CLOSEST CELL
                # ---------------------------------------------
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

            # =================================================
            # COUNT CELL × GENE
            # =================================================
            grp = joined.value_counts(
                [
                    "cell_uid",
                    "feature_name",
                ]
            )

            for (
                cell_gene,
                count,
            ) in grp.items():

                counts[
                    cell_gene
                ] += int(count)

        # =====================================================
        # SAVE TILE COUNTS
        # =====================================================
        if len(counts) > 0:
            df_out = pd.DataFrame(
                [
                    (
                        k[0],
                        k[1],
                        v,
                    )
                    for k, v in counts.items()
                ],
                columns=[
                    "cell_uid",
                    "gene",
                    "count",
                ],
            )

            out_path = os.path.join(
                out_dir,
                f"tile_{global_tid}.parquet",
            )

            df_out.to_parquet(
                out_path,
                index=False,
            )

        else:
            print(
                "  [INFO] No counts",
                flush=True,
            )


# =========================================================
# MAIN
# =========================================================
def main(
    root_dir,
    array_index,
    pixel_size,
    tile_size,
    chunk_size,
    n_splits,
    out_dir_name,
):

    root_dir = os.path.abspath(
        root_dir
    )

    # =====================================================
    # CHECK ROOT DIRECTORY
    # =====================================================
    if not os.path.isdir(
        root_dir
    ):

        raise FileNotFoundError(
            f"Root directory does not exist: "
            f"{root_dir}"
        )

    # =====================================================
    # CHECK ARRAY INDEX
    # =====================================================
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    # =====================================================
    # FIND GSM DATASETS
    # =====================================================
    gsm_list = sorted(
        [
            g
            for g in os.listdir(
                root_dir
            )
            if (
                g.startswith("GSM")
                and os.path.isdir(
                    os.path.join(
                        root_dir,
                        g,
                    )
                )
            )
        ]
    )

    if len(gsm_list) == 0:
        print(
            "[ERROR] No GSM folders found",
            flush=True,
        )
        return

    # =====================================================
    # TOTAL ARRAY JOBS
    # =====================================================
    total_gsm = len(
        gsm_list
    )

    total_jobs = (
        total_gsm
        * n_splits
    )

    # =====================================================
    # CHECK ARRAY RANGE
    # =====================================================
    job_idx = (
        array_index - 1
    )

    if job_idx >= total_jobs:
        print(
            f"[EXIT] Array index "
            f"{array_index} is outside valid range "
            f"1-{total_jobs}",
            flush=True,
        )
        return

    # =====================================================
    # MAP ARRAY JOB → GSM + TILE SPLIT
    # =====================================================
    gsm_idx = (
        job_idx // n_splits
    )

    tile_split = (
        job_idx % n_splits
    )

    gsm = gsm_list[
        gsm_idx
    ]


    # =====================================================
    # RUN
    # =====================================================
    process_gsm(
        root_dir=root_dir,
        gsm=gsm,
        tile_split=tile_split,
        pixel_size=pixel_size,
        tile_size=tile_size,
        chunk_size=chunk_size,
        n_splits=n_splits,
        out_dir_name=out_dir_name,
    )


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Assign transcripts to segmented cells "
            "and generate cell × gene counts "
            "using spatial tiles and LSF array jobs."
        )
    )

    parser.add_argument(
        "--root_dir",
        required=True,
        help=(
            "Root directory containing GSM folders."
        ),
    )

    parser.add_argument(
        "--array_index",
        type=int,
        required=True,
        help=(
            "1-based LSF array index, "
            "typically $LSB_JOBINDEX."
        ),
    )

    parser.add_argument(
        "--pixel_size",
        type=float,
        default=0.2125,
        help=(
            "Microns/pixel used to convert transcript "
            "coordinates to pixel coordinates. "
            "Default: 0.2125."
        ),
    )

    parser.add_argument(
        "--tile_size",
        type=int,
        default=1000,
        help=(
            "Global spatial tile size in pixels. "
            "Default: 1000."
        ),
    )

    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1_000_000,
        help=(
            "Number of transcript rows read per "
            "Parquet batch. "
            "Default: 1000000."
        ),
    )

    parser.add_argument(
        "--n_splits",
        type=int,
        default=50,
        help=(
            "Number of spatial tile splits per GSM. "
            "Default: 50."
        ),
    )

    parser.add_argument(
        "--out_dir_name",
        default="tile_counts",
        help=(
            "Output directory name inside each GSM. "
            "Default: tile_counts."
        ),
    )

    args = parser.parse_args()

    main(
        root_dir=args.root_dir,
        array_index=args.array_index,
        pixel_size=args.pixel_size,
        tile_size=args.tile_size,
        chunk_size=args.chunk_size,
        n_splits=args.n_splits,
        out_dir_name=args.out_dir_name,
    )