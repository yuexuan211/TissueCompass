#!/usr/bin/env python
import os
import argparse
import warnings
from pathlib import Path
import pandas as pd
from scipy.sparse import coo_matrix
import anndata as ad

warnings.filterwarnings("ignore", category=UserWarning)


# =========================================================
# PROCESS ONE GSM
# =========================================================

def process_gsm(gsm, root):

    tile_dir = root / gsm / "tile_counts"
    files = sorted(
        tile_dir.glob("tile_*.parquet")
    )

    if len(files) == 0:
        print(
            f"[SKIP] No tile files found: {tile_dir}",
            flush=True,
        )
        return

    # =====================================================
    # LOAD + CONCATENATE
    # =====================================================

    df = pd.concat(
        (
            pd.read_parquet(f)
            for f in files
        ),
        ignore_index=True,
    )

    if len(df) == 0:
        print(
            f"[SKIP] Empty tile data: {gsm}",
            flush=True,
        )
        return

    # =====================================================
    # CLEAN DATA
    # =====================================================

    df = df.dropna(
        subset=[
            "cell_uid",
            "gene",
            "count",
        ]
    )

    df["cell_uid"] = df["cell_uid"].astype(str)
    df["gene"] = df["gene"].astype(str)
    df["count"] = (
        df["count"]
        .fillna(0)
        .astype("int32")
    )

    # =====================================================
    # AGGREGATE COUNTS
    # =====================================================

    df = (
        df.groupby(
            [
                "cell_uid",
                "gene",
            ],
            as_index=False,
        )["count"]
        .sum()
    )

    if len(df) == 0:
        print(
            f"[SKIP] No counts after aggregation: {gsm}",
            flush=True,
        )
        return

    # =====================================================
    # BUILD SPARSE MATRIX
    # =====================================================

    cell_codes, cells = pd.factorize(
        df["cell_uid"]
    )

    gene_codes, genes = pd.factorize(
        df["gene"]
    )

    rows = cell_codes
    cols = gene_codes

    data = df["count"].values.astype(
        "int32"
    )

    X = coo_matrix(
        (
            data,
            (
                rows,
                cols,
            ),
        ),
        shape=(
            len(cells),
            len(genes),
        ),
        dtype="int32",
    ).tocsr()

    # =====================================================
    # BUILD ANNDATA
    # =====================================================

    adata = ad.AnnData(
        X=X
    )

    adata.obs = pd.DataFrame(
        index=pd.Index(
            cells,
            dtype="str",
        )
    )

    adata.var = pd.DataFrame(
        index=pd.Index(
            genes,
            dtype="str",
        )
    )

    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    # =====================================================
    # SAVE H5AD
    # =====================================================

    out_h5ad = (
        root / gsm / "adata.h5ad"
    )

    if out_h5ad.exists():
        print(
            f"[SKIP] Already exists: {out_h5ad}",
            flush=True,
        )
        return

    adata.write(
        out_h5ad
    )


# =========================================================
# MAIN
# =========================================================

def main(root, job_index):

    gsm_dirs = sorted(
        [
            d
            for d in root.iterdir()
            if (
                d.is_dir()
                and d.name.startswith("GSM")
            )
        ]
    )

    if len(gsm_dirs) == 0:
        print(
            f"[ERROR] No GSM folders found in {root}",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # CONVERT TO ZERO-BASED INDEX
    # -----------------------------------------------------

    job_idx = job_index - 1

    if job_idx < 0:
        print(
            f"[ERROR] Invalid job index: {job_index}",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # CHECK JOB RANGE
    # -----------------------------------------------------

    if job_idx >= len(gsm_dirs):
        print(
            f"[EXIT] No GSM for job {job_index}",
            flush=True,
        )
        return

    # -----------------------------------------------------
    # SELECT GSM
    # -----------------------------------------------------

    gsm = gsm_dirs[job_idx].name


    # -----------------------------------------------------
    # PROCESS
    # -----------------------------------------------------

    process_gsm(
        gsm=gsm,
        root=root,
    )

# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Combine tile-level cell × gene counts "
            "into an AnnData H5AD file."
        )
    )

    parser.add_argument(
        "--root",
        default="/path/to/your/data",
        help="Root directory containing GSM folders.",
    )

    parser.add_argument(
        "--job_index",
        type=int,
        default=None,
        help=(
            "1-based job index. "
            "If omitted, use LSB_JOBINDEX."
        ),
    )

    args = parser.parse_args()

    # -----------------------------------------------------
    # GET LSF ARRAY INDEX
    # -----------------------------------------------------

    if args.job_index is not None:
        job_index = args.job_index

    elif "LSB_JOBINDEX" in os.environ:
        job_index = int(
            os.environ["LSB_JOBINDEX"]
        )

    else:
        raise ValueError(
            "No job index provided. "
            "Use --job_index or submit through LSF."
        )

    # -----------------------------------------------------
    # RUN
    # -----------------------------------------------------

    main(
        root=Path(args.root),
        job_index=job_index,
    )