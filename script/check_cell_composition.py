#!/usr/bin/env python3

import os
import scanpy as sc
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

H5AD = "xenium_output/combined_xenium_clustered.h5ad"
OUTPUT_DIR = "celltype_composition"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD H5AD
# ============================================================

print(f"Loading: {H5AD}")

adata = sc.read_h5ad(H5AD)

print(f"Number of cells: {adata.n_obs}")
print(f"Number of genes: {adata.n_vars}")

print("\nadata.obs columns:")
print(adata.obs.columns.tolist())


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = ["dataset", "cell_type_clean"]

for col in required_columns:
    if col not in adata.obs.columns:
        raise ValueError(
            f"Required column '{col}' not found in adata.obs"
        )


# ============================================================
# EXTRACT CELL METADATA
# ============================================================

df = adata.obs[["dataset", "cell_type_clean"]].copy()

# Convert to string so there are no categorical issues
df["dataset"] = df["dataset"].astype(str)
df["cell_type_clean"] = df["cell_type_clean"].astype(str)


# ============================================================
# REMOVE MISSING VALUES
# ============================================================

before = len(df)

df = df[
    (df["dataset"] != "nan") &
    (df["cell_type_clean"] != "nan") &
    (df["dataset"] != "") &
    (df["cell_type_clean"] != "")
].copy()

after = len(df)

print(f"\nCells before removing missing metadata: {before}")
print(f"Cells after removing missing metadata:  {after}")
print(f"Cells removed:                          {before - after}")


# ============================================================
# 1. COUNTS: DATASET × CELL TYPE
# ============================================================

count_table = pd.crosstab(
    df["dataset"],
    df["cell_type_clean"]
)

print("\n============================================================")
print("CELL COUNTS")
print("============================================================")
print(count_table)


# Save counts
count_file = os.path.join(
    OUTPUT_DIR,
    "celltype_counts_by_dataset.csv"
)

count_table.to_csv(count_file)

print(f"\nSaved counts to:")
print(count_file)


# ============================================================
# 2. PERCENTAGE: DATASET × CELL TYPE
# ============================================================

percentage_table = (
    count_table
    .div(count_table.sum(axis=1), axis=0)
    * 100
)

print("\n============================================================")
print("CELL TYPE PERCENTAGE WITHIN EACH DATASET")
print("============================================================")
print(percentage_table.round(2))


# Save percentages
percentage_file = os.path.join(
    OUTPUT_DIR,
    "celltype_percentage_by_dataset.csv"
)

percentage_table.to_csv(percentage_file)

print(f"\nSaved percentages to:")
print(percentage_file)


# ============================================================
# 3. LONG-FORM TABLE
# ============================================================

long_table = (
    count_table
    .reset_index()
    .melt(
        id_vars="dataset",
        var_name="cell_type_clean",
        value_name="count"
    )
)

# Add total cells per dataset
dataset_totals = (
    df.groupby("dataset")
      .size()
      .rename("total_cells")
)

long_table["total_cells"] = (
    long_table["dataset"]
    .map(dataset_totals)
)

long_table["percentage"] = (
    long_table["count"] /
    long_table["total_cells"] *
    100
)

# Sort
long_table = long_table.sort_values(
    ["dataset", "percentage"],
    ascending=[True, False]
)

print("\n============================================================")
print("LONG-FORM RESULT")
print("============================================================")
print(long_table.head(30).to_string(index=False))


# Save long format
long_file = os.path.join(
    OUTPUT_DIR,
    "celltype_composition_long.csv"
)

long_table.to_csv(
    long_file,
    index=False
)

print(f"\nSaved long-format table to:")
print(long_file)


# ============================================================
# 4. DATASET TOTAL CELL COUNTS
# ============================================================

dataset_summary = (
    df.groupby("dataset")
      .size()
      .reset_index(name="total_cells")
      .sort_values("total_cells", ascending=False)
)

print("\n============================================================")
print("TOTAL CELLS PER DATASET")
print("============================================================")
print(dataset_summary.to_string(index=False))


dataset_summary_file = os.path.join(
    OUTPUT_DIR,
    "total_cells_by_dataset.csv"
)

dataset_summary.to_csv(
    dataset_summary_file,
    index=False
)


# ============================================================
# 5. OVERALL CELL TYPE COUNTS AND PERCENTAGES
# ============================================================

overall_counts = (
    df["cell_type_clean"]
    .value_counts()
    .rename_axis("cell_type_clean")
    .reset_index(name="count")
)

overall_counts["percentage"] = (
    overall_counts["count"] /
    overall_counts["count"].sum() *
    100
)

print("\n============================================================")
print("OVERALL CELL TYPE COMPOSITION")
print("============================================================")
print(overall_counts.to_string(index=False))


overall_file = os.path.join(
    OUTPUT_DIR,
    "overall_celltype_composition.csv"
)

overall_counts.to_csv(
    overall_file,
    index=False
)


# ============================================================
# DONE
# ============================================================

print("\n============================================================")
print("DONE")
print("============================================================")

print(f"\nOutput directory: {OUTPUT_DIR}")

print("\nFiles:")
print("  celltype_counts_by_dataset.csv")
print("  celltype_percentage_by_dataset.csv")
print("  celltype_composition_long.csv")
print("  total_cells_by_dataset.csv")
print("  overall_celltype_composition.csv")
