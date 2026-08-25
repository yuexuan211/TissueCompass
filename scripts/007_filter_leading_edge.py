#!/usr/bin/env python

import os
import argparse
import warnings
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# PROCESS ONE DATASET
# =========================================================
def process_dataset(dataset_dir, gene_file):
    parquet_files = sorted(dataset_dir.glob("*transcripts.parquet"))
    if len(parquet_files) == 0:
        parquet_files = sorted(dataset_dir.glob("*transcripts_genes_only.parquet"))
    if len(parquet_files) == 0:
        raise FileNotFoundError(f"No transcript parquet found in {dataset_dir}")

    transcripts_path = parquet_files[0]
    transcripts = pq.read_table(transcripts_path).to_pandas()

    # =====================================================
    # LOAD GENE LIST
    # =====================================================
    gene_path = Path(gene_file)
    if not gene_path.exists():
        raise FileNotFoundError(f"Gene list not found: {gene_path}")

    with open(gene_path) as f:
        genes = list({line.strip().upper() for line in f if line.strip()})

    # =====================================================
    # CHECK GENE COLUMN
    # =====================================================
    gene_col = "feature_name"
    if gene_col not in transcripts.columns:
        raise ValueError(f"Column '{gene_col}' not found in transcript parquet")

    # =====================================================
    # NORMALIZE GENE NAMES
    # =====================================================
    transcripts[gene_col] = transcripts[gene_col].astype(str).str.strip().str.upper()

    # =====================================================
    # FILTER TRANSCRIPTS
    # =====================================================
    filtered = transcripts[transcripts[gene_col].isin(genes)].copy()

    # =====================================================
    # SAVE OUTPUT
    # =====================================================
    output_file = dataset_dir / "filtered_transcripts.parquet"
    filtered.to_parquet(output_file, index=False)

# =========================================================
# LOAD TSV MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = pd.read_csv(manifest_path, sep="\t")

    required_columns = ["dataset", "path"]
    missing = [c for c in required_columns if c not in manifest.columns]
    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    manifest = manifest.dropna(subset=required_columns).reset_index(drop=True)
    if len(manifest) == 0:
        raise ValueError("Manifest contains no valid entries")

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(root_dir, manifest_path, gene_file, job_index):
    root_dir = Path(root_dir)

    if not root_dir.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root_dir}")
    if job_index < 1:
        raise ValueError("--job_index must be >= 1")

    manifest = load_manifest(manifest_path)

    # =====================================================
    # ONE JOB = ONE MANIFEST ROW
    # =====================================================
    job_idx = job_index - 1
    if job_idx >= len(manifest):
        print(f"[EXIT] Job {job_index} has no corresponding manifest entry", flush=True)
        return

    row = manifest.iloc[job_idx]
    dataset = str(row["dataset"])
    dataset_dir = Path(str(row["path"]))

    if not dataset_dir.is_absolute():
        dataset_dir = root_dir / dataset_dir

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist for {dataset}: {dataset_dir}")

    # =====================================================
    # PROCESS
    # =====================================================
    process_dataset(dataset_dir=dataset_dir, gene_file=gene_file)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter transcript parquet files using a gene list for one dataset from a TSV manifest.")
    parser.add_argument("--root_dir", default="/path/to/your/data", help="Root directory used to resolve relative manifest paths.")
    parser.add_argument("--manifest", required=True, help="TSV manifest containing dataset and path columns.")
    parser.add_argument("--gene_file", default="leading.txt", help="Text file containing genes to retain, one gene per line.")
    parser.add_argument("--job_index", type=int, default=None, help="1-based LSF array index. If omitted, use LSB_JOBINDEX.")
    args = parser.parse_args()

    if args.job_index is not None:
        job_index = args.job_index
    elif "LSB_JOBINDEX" in os.environ:
        job_index = int(os.environ["LSB_JOBINDEX"])
    else:
        raise ValueError("No job index provided. Use --job_index or submit through LSF.")

    main(root_dir=Path(args.root_dir), manifest_path=Path(args.manifest), gene_file=args.gene_file, job_index=job_index)
