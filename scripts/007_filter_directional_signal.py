#!/usr/bin/env python
import argparse
from pathlib import Path
import pyarrow.parquet as pq

def process_dataset(dataset_path, gene_file):
    path, gene_path = Path(dataset_path), Path(gene_file)
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {path}")
    transcripts_path = path / f"{path.resolve().name}_transcripts.parquet"
    if not transcripts_path.is_file():
        raise FileNotFoundError(f"Transcript file not found: {transcripts_path}")
    if not gene_path.is_file():
        raise FileNotFoundError(f"Gene list not found: {gene_path}")
    with gene_path.open() as handle:
        genes = {line.strip().upper() for line in handle if line.strip()}
    if not genes:
        raise ValueError(f"Gene list is empty: {gene_path}")
    transcripts = pq.read_table(transcripts_path).to_pandas()
    if "feature_name" not in transcripts.columns:
        raise ValueError(f"Column 'feature_name' not found: {transcripts_path}")
    transcripts["feature_name"] = transcripts["feature_name"].astype(str).str.strip().str.upper()
    filtered = transcripts.loc[transcripts["feature_name"].isin(genes)].copy()
    filtered.to_parquet(path / "filtered_transcripts.parquet", index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter transcripts by a gene list.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--gene_file", type=Path, default=Path("leading.txt"), help="Gene list: one gene per line.")
    args = parser.parse_args()
    process_dataset(args.dataset_path, args.gene_file)

