#!/usr/bin/env python
import os
import sys
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import geopandas as gpd
from shapely.geometry import Polygon, box

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# CONFIG
# =========================================================

PIXEL_SIZE = 0.2125
TILE_SIZE = 1000
CHUNK_SIZE = 1_000_000
ROOT_DIR = "/path/to/your/transcripts_data"
OUT_DIR_NAME = "tile_counts"
N_SPLITS = 50


# =========================================================
# JOB INDEX (LSF ARRAY)
# =========================================================

JOB_INDEX = (
    int(
        os.environ.get(
            "LSB_JOBINDEX",
            1,
        )
    )
    - 1
)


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
# PROCESS ONE GSM
# =========================================================
def process_gsm(
    gsm,
    tile_split,
):

    gsm_dir = os.path.join(
        ROOT_DIR,
        gsm,
    )

    # =====================================================
    # FIND TRANSCRIPT FILE
    # =====================================================

    tx_files = [f for f in os.listdir(gsm_dir) if f.endswith("transcripts.parquet")]

    if len(tx_files) == 0:
        print(f"❌ No transcripts_genes_only.parquet " f"file in {gsm}")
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
        OUT_DIR_NAME,
    )

    os.makedirs(
        out_dir,
        exist_ok=True,
    )

    seg_path = os.path.join(
        gsm_dir,
        "stitched.parquet",
    )

    if not os.path.exists(seg_path):
        print(
            "❌ Missing cell segmentation:",
            seg_path,
        )
        return

    # =====================================================
    # LOAD ONLY CELL COLUMNS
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
        print(f"❌ Failed to load segmentation: {e}")
        return

    # =====================================================
    # REMOVE MISSING BOUNDARIES
    # =====================================================

    cells = cells[cells["cell_boundary_global"].notna()].copy()

    if len(cells) == 0:
        print("❌ No cells with boundaries")
        return

    # =====================================================
    # CONVERT BOUNDARIES
    # =====================================================

    coords = cells["cell_boundary_global"].map(fast_fix)

    # =====================================================
    # REMOVE INVALID COORDINATES
    # =====================================================

    valid_coords = coords.notna()
    cells = cells[valid_coords].copy()
    coords = coords[valid_coords]

    if len(cells) == 0:
        print("❌ No valid cell boundaries")
        return

    # =====================================================
    # CREATE POLYGONS
    # =====================================================

    cells["geometry"] = [make_cell_polygon(c) for c in coords]
    cells = cells[cells["geometry"].notna()].copy()

    if len(cells) == 0:
        print("❌ No valid cell polygons")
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

    cell_sindex = gdf_cells.sindex

    # =====================================================
    # RELEASE MEMORY
    # =====================================================

    del cells
    del coords

    # =====================================================
    # BUILD GLOBAL TILES
    # =====================================================

    minx, miny, maxx, maxy = gdf_cells.total_bounds

    if np.isnan(minx):
        print("❌ Invalid segmentation bounds")
        return

    tiles = [
        box(
            x,
            y,
            x + TILE_SIZE,
            y + TILE_SIZE,
        )
        for x in np.arange(
            minx,
            maxx,
            TILE_SIZE,
        )
        for y in np.arange(
            miny,
            maxy,
            TILE_SIZE,
        )
    ]

    # =====================================================
    # SPLIT TILES ACROSS JOBS
    # =====================================================

    tiles_per_job = int(np.ceil(len(tiles) / N_SPLITS))
    start = tile_split * tiles_per_job
    end = min(
        start + tiles_per_job,
        len(tiles),
    )

    tiles = tiles[start:end]

    if len(tiles) == 0:
        print("[EXIT] No tiles for this job")
        return

    # =====================================================
    # OPEN TRANSCRIPT PARQUET
    # =====================================================

    try:
        pq_file = pq.ParquetFile(raw_tx_path)
    except Exception as e:
        print(f"❌ Cannot open transcript file: {e}")
        return

    # =====================================================
    # PROCESS EACH TILE
    # =====================================================

    for tid, tile in enumerate(tiles):

        global_tid = start + tid
        cell_idx = list(
            cell_sindex.query(
                tile,
                predicate="intersects",
            )
        )

        if len(cell_idx) == 0:
            print("  ⚠️ no cells")
            continue

        cells_tile = gdf_cells.iloc[cell_idx]
        counts = defaultdict(int)

        # =================================================
        # READ TRANSCRIPTS IN CHUNKS
        # =================================================

        for batch in pq_file.iter_batches(batch_size=CHUNK_SIZE):

            try:
                tx = batch.to_pandas()

            except Exception as e:
                print(f"  [ERROR] batch conversion: {e}")
                continue

            # =================================================
            # CONVERT TRANSCRIPT COORDINATES
            # =================================================

            tx["x_pixel"] = tx["x_location"] / PIXEL_SIZE
            tx["y_pixel"] = tx["y_location"] / PIXEL_SIZE

            # =================================================
            # KEEP TRANSCRIPTS INSIDE TILE
            # =================================================

            mask = (
                (tx["x_pixel"] >= tile.bounds[0])
                & (tx["x_pixel"] < tile.bounds[2])
                & (tx["y_pixel"] >= tile.bounds[1])
                & (tx["y_pixel"] < tile.bounds[3])
            )

            tx = tx[mask]

            if tx.empty:
                continue

            # =================================================
            # CREATE TRANSCRIPT POINTS
            # =================================================

            gdf_tx = gpd.GeoDataFrame(
                tx[["feature_name"]],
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
            # =================================================

            dup_counts = joined.index.value_counts()
            dup_idx = dup_counts[dup_counts > 1].index

            if len(dup_idx) > 0:

                joined = joined.reset_index().rename(columns={"index": "tx_id"})
                dup_mask = joined["tx_id"].isin(dup_idx)

                cx = cells_tile.loc[
                    joined.loc[
                        dup_mask,
                        "index_right",
                    ],
                    "global_x",
                ].values

                cy = cells_tile.loc[
                    joined.loc[
                        dup_mask,
                        "index_right",
                    ],
                    "global_y",
                ].values

                # ---------------------------------------------
                # Transcript coordinates
                # ---------------------------------------------

                px = joined.loc[
                    dup_mask,
                    "geometry",
                ].x.values

                py = joined.loc[
                    dup_mask,
                    "geometry",
                ].y.values

                # ---------------------------------------------
                # Distance to cell centroid
                # ---------------------------------------------

                joined.loc[
                    dup_mask,
                    "centroid_dist",
                ] = np.sqrt((px - cx) ** 2 + (py - cy) ** 2)

                # ---------------------------------------------
                # Keep closest cell
                # ---------------------------------------------

                joined = joined.sort_values(
                    [
                        "tx_id",
                        "centroid_dist",
                    ]
                ).drop_duplicates(
                    subset="tx_id",
                    keep="first",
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

                counts[cell_gene] += int(count)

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

            print(
                "  ✅ saved:",
                out_path,
            )

        else:

            print("  ⚠️ no counts")


# =========================================================
# MAIN
# =========================================================


def main():

    gsm_list = sorted(
        [
            g
            for g in os.listdir(ROOT_DIR)
            if g.startswith("GSM")
            and os.path.isdir(
                os.path.join(
                    ROOT_DIR,
                    g,
                )
            )
        ]
    )

    if len(gsm_list) == 0:
        print("❌ No GSM folders found")
        sys.exit(1)

    # =====================================================
    # TOTAL JOBS
    # =====================================================

    total_gsm = len(gsm_list)
    total_jobs = total_gsm * N_SPLITS

    if JOB_INDEX < 0:
        print("❌ Invalid job index")
        sys.exit(1)

    if JOB_INDEX >= total_jobs:
        sys.exit(0)

    # =====================================================
    # MAP JOB → GSM + TILE SPLIT
    # =====================================================

    gsm_idx = JOB_INDEX // N_SPLITS
    tile_split = JOB_INDEX % N_SPLITS
    gsm = gsm_list[gsm_idx]

    # =====================================================
    # RUN
    # =====================================================

    process_gsm(
        gsm,
        tile_split,
    )


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
