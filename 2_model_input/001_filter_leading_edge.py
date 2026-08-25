#!/usr/bin/env python
import os
import argparse
import warnings
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# =========================================================
# PROCESS ONE GSM
# =========================================================

def process_gsm(
    gsm_dir,
    gene_file,
):

    parquet_files = sorted(
        gsm_dir.glob("*transcripts.parquet")
    )

    if len(parquet_files) == 0:
        parquet_files = sorted(
            gsm_dir.glob("*transcripts_genes_only.parquet")
        )

    if len(parquet_files) == 0:
        raise FileNotFoundError(
            f"No transcript parquet found in {gsm_dir}"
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
        genes = [
            line.strip().upper()
            for line in f
            if line.strip()
        ]

    genes = list(set(genes))

    # =====================================================
    # CHECK GENE COLUMN
    # =====================================================

    gene_col = "feature_name"
    if gene_col not in transcripts.columns:
        raise ValueError(
            f"Column '{gene_col}' not found "
            f"in transcript parquet"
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
        gsm_dir / "filtered_transcripts.parquet"
    )

    filtered.to_parquet(
        output_file,
        index=False,
    )


# =========================================================
# MAIN
# =========================================================

def main(
    root_dir,
    gene_file,
    job_index,
):

    gsm_list = sorted(
        [
            d
            for d in root_dir.iterdir()
            if (
                d.is_dir()
                and d.name.startswith("GSM")
            )
        ]
    )

    if len(gsm_list) == 0:
        raise ValueError(
            f"No GSM folders found in {root_dir}"
        )

    job_idx = job_index - 1

    if job_idx < 0:
        raise IndexError(
            f"Invalid job index: {job_index}"
        )

    if job_idx >= len(gsm_list):
        print(
            f"[EXIT] Job {job_index} exceeds "
            f"{len(gsm_list)} GSM folders",
            flush=True,
        )
        return

    gsm_dir = gsm_list[job_idx]

    # =====================================================
    # PROCESS
    # =====================================================

    process_gsm(
        gsm_dir=gsm_dir,
        gene_file=gene_file,
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Filter transcript parquet files "
            "using a gene list for one GSM."
        )
    )

    parser.add_argument(
        "--root_dir",
        default="/path/to/your/data",
        help=(
            "Root directory containing GSM folders."
        ),
    )

    parser.add_argument(
        "--gene_file",
        default="leading.txt",
        help=(
            "Text file containing genes to retain, "
            "one gene per line."
        ),
    )

    parser.add_argument(
        "--job_index",
        type=int,
        default=None,
        help=(
            "1-based LSF array index. "
            "If omitted, use LSB_JOBINDEX."
        ),
    )

    args = parser.parse_args()

    # =====================================================
    # GET JOB INDEX
    # =====================================================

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

    # =====================================================
    # RUN
    # =====================================================

    main(
        root_dir=Path(args.root_dir),
        gene_file=args.gene_file,
        job_index=job_index,
    )