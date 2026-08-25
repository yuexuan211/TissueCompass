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
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")

    required = ["dataset", "path"]
    missing = [c for c in required if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    manifest = manifest.dropna(subset=required).reset_index(drop=True)
    if len(manifest) == 0:
        raise ValueError("Manifest contains no valid entries")

    return manifest


# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_gsm(gsm):
    gsm = Path(gsm)
    tile_dir = gsm / "tile_counts"
    files = sorted(tile_dir.glob("tile_*.parquet"))

    if len(files) == 0:
        print(f"[SKIP] {gsm.name}: no tile files", flush=True)
        return

    out_h5ad = gsm / "adata.h5ad"
    if out_h5ad.exists():
        print(f"[SKIP] {gsm.name}: adata.h5ad exists", flush=True)
        return

    # =====================================================
    # LOAD + CONCATENATE
    # =====================================================
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    if len(df) == 0:
        print(f"[SKIP] {gsm.name}: empty tile data", flush=True)
        return

    # =====================================================
    # CLEAN DATA
    # =====================================================
    df = df.dropna(subset=["cell_uid", "gene", "count"])
    df["cell_uid"] = df["cell_uid"].astype(str)
    df["gene"] = df["gene"].astype(str)
    df["count"] = df["count"].fillna(0).astype("int32")

    # =====================================================
    # AGGREGATE COUNTS
    # =====================================================
    df = df.groupby(["cell_uid", "gene"], as_index=False)["count"].sum()
    if len(df) == 0:
        print(f"[SKIP] {gsm.name}: no counts", flush=True)
        return

    # =====================================================
    # BUILD SPARSE MATRIX
    # =====================================================
    cell_codes, cells = pd.factorize(df["cell_uid"])
    gene_codes, genes = pd.factorize(df["gene"])
    data = df["count"].values.astype("int32")

    X = coo_matrix((data, (cell_codes, gene_codes)), shape=(len(cells), len(genes)), dtype="int32").tocsr()

    # =====================================================
    # BUILD ANNDATA
    # =====================================================
    adata = ad.AnnData(X=X)
    adata.obs = pd.DataFrame(index=pd.Index(cells, dtype="str"))
    adata.var = pd.DataFrame(index=pd.Index(genes, dtype="str"))
    adata.obs_names_make_unique()
    adata.var_names_make_unique()

    # =====================================================
    # SAVE H5AD
    # =====================================================
    adata.write(out_h5ad)


# =========================================================
# MAIN
# =========================================================
def main(root, manifest_path, array_index):
    root = Path(root)

    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    manifest = load_manifest(manifest_path)

    # =====================================================
    # LSF 1-BASED → MANIFEST 0-BASED
    # =====================================================
    job_idx = array_index - 1
    if job_idx >= len(manifest):
        print(f"[EXIT] Job {array_index}: no manifest entry", flush=True)
        return

    row = manifest.iloc[job_idx]
    gsm = Path(str(row["path"]))

    if not gsm.is_absolute():
        gsm = root / gsm

    gsm = gsm.resolve()
    if not gsm.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {gsm}")

    # =====================================================
    # PROCESS
    # =====================================================
    process_gsm(gsm)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine tile-level cell × gene counts into an AnnData H5AD file.")
    parser.add_argument("--root", default=".", help="Root directory used for relative manifest paths.")
    parser.add_argument("--manifest", required=True, help="TSV manifest containing dataset and path columns.")
    parser.add_argument("--array_index", type=int, default=None, help="1-based LSF array index. If omitted, use $LSB_JOBINDEX.")
    args = parser.parse_args()

    if args.array_index is not None:
        array_index = args.array_index
    elif "LSB_JOBINDEX" in os.environ:
        array_index = int(os.environ["LSB_JOBINDEX"])
    else:
        raise ValueError("No job index provided. Use --array_index or submit through LSF.")

    main(root=Path(args.root), manifest_path=args.manifest, array_index=array_index)
