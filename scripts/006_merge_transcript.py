#!/usr/bin/env python

import argparse
from pathlib import Path
import warnings
import anndata as ad
import pandas as pd
from scipy.sparse import coo_matrix
warnings.filterwarnings("default")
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

    required = {
        "sample_id",
        "path",
    }

    missing = required - set(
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
def process_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    tile_dir = (
        dataset_path / "tile_counts"
    )

    if not tile_dir.is_dir():
        raise FileNotFoundError(
            f"tile_counts directory does not exist: "
            f"{tile_dir}"
        )

    files = sorted(
        tile_dir.glob("tile_*.parquet")
    )

    if len(files) == 0:
        raise FileNotFoundError(
            f"No tile_*.parquet files found in: "
            f"{tile_dir}"
        )

    out_h5ad = (
        dataset_path / "adata.h5ad"
    )

    if out_h5ad.exists():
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

    if df.empty:
        raise RuntimeError(
            f"All tile count files are empty: "
            f"{tile_dir}"
        )

    # =====================================================
    # VALIDATE COLUMNS
    # =====================================================
    required_columns = {
        "cell_uid",
        "gene",
        "count",
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Tile count files are missing columns: "
            f"{sorted(missing)}"
        )

    # =====================================================
    # CLEAN DATA
    # =====================================================
    df = df.dropna(
        subset=[
            "cell_uid",
            "gene",
            "count",
        ]
    ).copy()

    if df.empty:
        raise RuntimeError(
            f"No valid counts after cleaning: "
            f"{tile_dir}"
        )

    df["cell_uid"] = (
        df["cell_uid"].astype(str)
    )

    df["gene"] = (
        df["gene"].astype(str)
    )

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
            ["cell_uid", "gene"],
            as_index=False,
        )["count"]
        .sum()
    )

    if df.empty:
        raise RuntimeError(
            f"No counts after aggregation: "
            f"{tile_dir}"
        )

    # =====================================================
    # BUILD SPARSE MATRIX
    # =====================================================
    cell_codes, cells = pd.factorize(
        df["cell_uid"]
    )

    gene_codes, genes = pd.factorize(
        df["gene"]
    )

    data = df["count"].values.astype(
        "int32"
    )

    X = coo_matrix(
        (
            data,
            (
                cell_codes,
                gene_codes,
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
    adata = ad.AnnData(X=X)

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
    adata.write(out_h5ad)

    if not out_h5ad.exists():
        raise RuntimeError(
            f"AnnData output was not created: "
            f"{out_h5ad}"
        )

# =========================================================
# MAIN
# =========================================================
def main(
    manifest_path,
    array_index,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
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

    sample_id = str(
        manifest.iloc[job_idx]["sample_id"]
    )

    dataset_path = Path(
        manifest.iloc[job_idx]["path"]
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path for '{sample_id}' "
            f"does not exist: {dataset_path}"
        )

    process_dataset(
        dataset_path
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine tile-level cell × gene counts into an AnnData H5AD file.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        array_index=args.array_index,
    )