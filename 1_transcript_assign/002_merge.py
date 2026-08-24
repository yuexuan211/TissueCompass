#!/usr/bin/env python
import os
import sys
import glob
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix
import anndata as ad
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
# =========================================================
# SETTINGS
# =========================================================
ROOT = "/path/to/your/tile_counts"


# =========================================================
# PROCESS ONE GSM
# =========================================================
def process_gsm(gsm):

    tile_dir = Path(ROOT) / gsm / "tile_counts"
    files = sorted(tile_dir.glob("tile_*.parquet"))

    if len(files) == 0:
        print("no tile files, skipping")
        return

    # =====================================================
    # LOAD + CONCATENATE
    # =====================================================
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)

    df = df.dropna(subset=["cell_uid", "gene", "count"])

    df["cell_uid"] = df["cell_uid"].astype(str)
    df["gene"] = df["gene"].astype(str)
    df["count"] = df["count"].fillna(0).astype("int32")

    # =====================================================
    # AGGREGATE COUNTS
    # =====================================================
    df = df.groupby(["cell_uid", "gene"], as_index=False)["count"].sum()

    # =====================================================
    # BUILD SPARSE MATRIX
    # =====================================================
    cell_codes, cells = pd.factorize(df["cell_uid"])
    gene_codes, genes = pd.factorize(df["gene"])
    rows = cell_codes
    cols = gene_codes
    data = df["count"].values.astype("int32")

    X = coo_matrix(
        (data, (rows, cols)), shape=(len(cells), len(genes)), dtype="int32"
    ).tocsr()

    # =====================================================
    # BUILD ANNDATA
    # =====================================================

    adata = ad.AnnData(X=X.copy())
    adata.obs = pd.DataFrame(index=pd.Index(cells, dtype="str"))
    adata.var = pd.DataFrame(index=pd.Index(genes, dtype="str"))
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    # =====================================================
    # SAVE H5AD
    # =====================================================
    out_h5ad = Path(ROOT) / gsm / "adata.h5ad"
    adata.write(out_h5ad)


# =========================================================
# MAIN (LSF ARRAY ENTRY)
# =========================================================
def main():

    gsm_dirs = sorted(
        [d for d in Path(ROOT).iterdir() if d.is_dir() and d.name.startswith("GSM")]
    )

    if len(gsm_dirs) == 0:
        print("❌ No GSM folders found")
        return

    # -----------------------------------------------------
    # ARRAY INDEX
    # -----------------------------------------------------
    if len(sys.argv) < 2:
        print("❌ Missing array index")
        sys.exit(1)

    job_idx = int(sys.argv[1]) - 1

    if job_idx >= len(gsm_dirs):
        print(f"❌ No GSM for index {job_idx + 1}")
        return

    gsm = gsm_dirs[job_idx]

    # -----------------------------------------------------
    # RUN
    # -----------------------------------------------------
    process_gsm(gsm)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
