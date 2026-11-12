#!/usr/bin/env python
import argparse
from pathlib import Path
import anndata as ad
import pandas as pd
from scipy.sparse import coo_matrix

def process_dataset(dataset_path):
    path = Path(dataset_path)
    tile_dir, output = path / "tile_counts", path / "adata.h5ad"
    if not tile_dir.is_dir():
        raise FileNotFoundError(f"Tile count directory does not exist: {tile_dir}")
    files = sorted(p for p in tile_dir.glob("tile_*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No tile count files found: {tile_dir}")
    if output.exists():
        return
    df = pd.concat((pd.read_parquet(file) for file in files), ignore_index=True)
    missing = {"cell_uid", "gene", "count"} - set(df.columns)
    if missing:
        raise ValueError(f"Tile count files are missing columns: {sorted(missing)}")
    df = df.dropna(subset=["cell_uid", "gene", "count"]).copy()
    if df.empty:
        raise RuntimeError(f"No valid counts found: {tile_dir}")
    df["cell_uid"], df["gene"] = df["cell_uid"].astype(str), df["gene"].astype(str)
    df["count"] = df["count"].astype("int32")
    df = df.groupby(["cell_uid", "gene"], as_index=False)["count"].sum()
    cell_codes, cells = pd.factorize(df["cell_uid"])
    gene_codes, genes = pd.factorize(df["gene"])
    matrix = coo_matrix((df["count"].to_numpy(dtype="int32"), (cell_codes, gene_codes)),
                        shape=(len(cells), len(genes)), dtype="int32").tocsr()
    adata = ad.AnnData(X=matrix, obs=pd.DataFrame(index=pd.Index(cells, dtype=str)),
                      var=pd.DataFrame(index=pd.Index(genes, dtype=str)))
    adata.obs_names_make_unique()
    adata.var_names_make_unique()
    adata.write_h5ad(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine tile counts into AnnData.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    args = parser.parse_args()
    process_dataset(args.dataset_path)
