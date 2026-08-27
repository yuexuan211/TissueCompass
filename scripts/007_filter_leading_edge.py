#!/usr/bin/env python

import argparse
from pathlib import Path
import warnings
import pandas as pd
import pyarrow.parquet as pq
warnings.filterwarnings("default")
# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset_path, gene_file):
    dataset_path = Path(dataset_path)

    parquet_files = sorted(
        dataset_path.glob("*transcripts.parquet")
    )

    if len(parquet_files) == 0:
        parquet_files = sorted(
            dataset_path.glob("*transcripts_genes_only.parquet")
        )

    if len(parquet_files) == 0:
        raise FileNotFoundError(
            f"No transcript parquet found in {dataset_path}"
        )

    if len(parquet_files) > 1:
        raise RuntimeError(
            f"Multiple transcript parquet files found in "
            f"{dataset_path}: {[f.name for f in parquet_files]}"
        )

    transcripts_path = parquet_files[0]

    transcripts = pq.read_table(
        transcripts_path
    ).to_pandas()

    # =====================================================
    # LOAD GENE LIST
    # =====================================================
    gene_path = Path(gene_file)

    if not gene_path.exists():
        raise FileNotFoundError(
            f"Gene list not found: {gene_path}"
        )

    with open(gene_path) as f:
        genes = {
            line.strip().upper()
            for line in f
            if line.strip()
        }

    if len(genes) == 0:
        raise ValueError(
            f"Gene list is empty: {gene_path}"
        )

    # =====================================================
    # CHECK GENE COLUMN
    # =====================================================
    gene_col = "feature_name"

    if gene_col not in transcripts.columns:
        raise ValueError(
            f"Column '{gene_col}' not found in "
            f"{transcripts_path}"
        )

    # =====================================================
    # NORMALIZE GENE NAMES
    # =====================================================
    transcripts[gene_col] = (
        transcripts[gene_col]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # =====================================================
    # FILTER TRANSCRIPTS
    # =====================================================
    filtered = transcripts[
        transcripts[gene_col].isin(genes)
    ].copy()

    # =====================================================
    # SAVE OUTPUT
    # =====================================================
    output_file = (
        dataset_path / "filtered_transcripts.parquet"
    )

    filtered.to_parquet(
        output_file,
        index=False,
    )

    if not output_file.exists():
        raise RuntimeError(
            f"Filtered transcript output was not created: "
            f"{output_file}"
        )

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

    missing = (
        required_columns
        - set(manifest.columns)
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
# MAIN
# =========================================================
def main(
    manifest_path,
    gene_file,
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
        str(manifest.iloc[job_idx]["path"])
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path for '{sample_id}' "
            f"does not exist: {dataset_path}"
        )

    process_dataset(
        dataset_path=dataset_path,
        gene_file=gene_file,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter transcript parquet files using a gene list for one dataset from a TSV manifest.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--gene_file", type=Path, default=Path("leading.txt"), help="Text file containing genes to retain, one gene per line.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        gene_file=args.gene_file,
        array_index=args.array_index,
    )