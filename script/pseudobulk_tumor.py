import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

##############################################################################
# INPUT
##############################################################################

H5AD = "front_microenvironment/xenium_with_microenvironment.h5ad"

OUTPUT_DIR = "pseudobulk_tumor"

os.makedirs(OUTPUT_DIR, exist_ok=True)


##############################################################################
# PARAMETERS
##############################################################################

DATASETS = [
    "GSM_atera_breast",
    "GSM_atera_cervix",
    "GSM_coad",
    "GSM_lung",
    "GSM_ov",
    "GSM_ovarian_ff",
    "zenodo17212542_prostate",
    "zenodo18000256_ovarian",
]

CELLTYPE = "tumor"


##############################################################################
# LOAD
##############################################################################

adata = sc.read_h5ad(H5AD)

print("Loaded:", adata.shape)

print("X dtype:", adata.X.dtype if adata.X is not None else None)

print("Available layers:", list(adata.layers.keys()))


##############################################################################
# CHECK COUNTS LAYER
##############################################################################

if "counts" not in adata.layers:

    raise ValueError(
        'adata.layers["counts"] does not exist. '
        "Available layers: "
        f"{list(adata.layers.keys())}"
    )

counts_layer = adata.layers["counts"]

print('Using adata.layers["counts"] as the count matrix.')

print("counts layer shape:", counts_layer.shape)

print("counts layer dtype:", counts_layer.dtype)

if counts_layer.shape != adata.shape:

    raise ValueError(
        'adata.layers["counts"] shape does not match '
        f"adata.shape: {counts_layer.shape} vs {adata.shape}"
    )


##############################################################################
# REQUIRED COLUMNS
##############################################################################

required_cols = [
    "dataset",
    "cell_type_clean",
    "migration_cluster",
    "microenvironment_cluster",
    "origin_x",
    "origin_y",
    "cluster_direction_rad",
]

missing = [x for x in required_cols if x not in adata.obs.columns]

if missing:

    raise ValueError(f"Missing columns in adata.obs: {missing}")


##############################################################################
# KEEP CELLS
##############################################################################

keep = (
    adata.obs["dataset"].isin(DATASETS)
    & (adata.obs["cell_type_clean"] == CELLTYPE)
    & adata.obs["migration_cluster"].notna()
    & adata.obs["microenvironment_cluster"].notna()
)

adata = adata[keep].copy()

print("Cells retained:", adata.n_obs)


##############################################################################
# GET COUNTS FOR RETAINED CELLS
##############################################################################

# Important:
# After subsetting adata, use the corresponding subset of the counts layer.
#
# adata.layers["counts"] is automatically subset along with adata when
# adata = adata[keep].copy() is performed.

counts_layer = adata.layers["counts"]

if counts_layer is None:

    raise ValueError('adata.layers["counts"] is None. ' "A count matrix is required.")

print('Using adata.layers["counts"] for pseudobulk aggregation.')

print("Subset counts shape:", counts_layer.shape)


##############################################################################
# GROUP BY DATASET + MIGRATION CLUSTER
##############################################################################

groups = adata.obs.groupby(
    [
        "dataset",
        "migration_cluster",
    ],
    sort=False,
).indices


##############################################################################
# AGGREGATE
##############################################################################

count_columns = []

metadata = []


for (dataset, migration_cluster), indices in groups.items():

    ##########################################################################
    # COUNTS FROM adata.layers["counts"]
    ##########################################################################

    mat = counts_layer[indices]

    if sparse.issparse(mat):

        summed = np.asarray(mat.sum(axis=0)).ravel()

    else:

        summed = np.asarray(mat.sum(axis=0)).ravel()

    total_counts = summed.sum()

    ##########################################################################
    # CHECK ZERO COUNTS
    ##########################################################################

    if total_counts == 0:

        print(f"WARNING: zero counts for " f"{dataset} / {migration_cluster}")

        continue

    ##########################################################################
    # PSEUDOBULK ID
    ##########################################################################

    pseudobulk_id = f"{dataset}_migration_cluster_" f"{migration_cluster}"

    ##########################################################################
    # MICROENVIRONMENT
    ##########################################################################

    microenv_counts = adata.obs.iloc[indices]["microenvironment_cluster"].value_counts(
        dropna=False
    )

    dominant_microenv = microenv_counts.index[0]

    ##########################################################################
    # CLUSTER-LEVEL METADATA
    ##########################################################################

    row = adata.obs.iloc[indices[0]]

    ##########################################################################
    # SAVE COUNTS
    ##########################################################################

    count_columns.append(summed)

    ##########################################################################
    # SAVE METADATA
    ##########################################################################

    metadata.append(
        {
            "pseudobulk_id": pseudobulk_id,
            "sample": dataset,
            "dataset": dataset,
            "migration_cluster": migration_cluster,
            "microenvironment_cluster": dominant_microenv,
            "cluster_n_cells": len(indices),
            "total_raw_counts": int(total_counts),
            "origin_x": row["origin_x"],
            "origin_y": row["origin_y"],
            "cluster_direction_rad": row["cluster_direction_rad"],
        }
    )


##############################################################################
# CREATE COUNTS MATRIX
##############################################################################

if len(count_columns) == 0:

    raise ValueError("No pseudobulk groups were generated.")


counts = pd.DataFrame(
    np.column_stack(count_columns),
    index=adata.var_names,
    columns=[x["pseudobulk_id"] for x in metadata],
)


##############################################################################
# CREATE METADATA
##############################################################################

metadata = pd.DataFrame(metadata)


##############################################################################
# VERIFY
##############################################################################

assert counts.shape[1] == metadata.shape[0]

assert np.all(counts.columns == metadata["pseudobulk_id"].values)


##############################################################################
# CHECK FOR NA MIGRATION CLUSTERS
##############################################################################

if metadata["migration_cluster"].isna().any():

    raise ValueError("migration_cluster contains NA. " "Stopping before saving.")


##############################################################################
# CHECK COUNTS ARE INTEGER-LIKE
##############################################################################

if not np.allclose(counts.values, np.round(counts.values)):

    raise ValueError(
        'adata.layers["counts"] contains ' "non-integer values. Expected raw counts."
    )

counts = counts.astype(np.int64)


##############################################################################
# PRINT SUMMARY
##############################################################################

print()
print("=" * 70)
print("PSEUDOBULK SUMMARY")
print("=" * 70)

print("Number of pseudobulk groups:", metadata.shape[0])

print("Number of genes:", counts.shape[0])

print("Total pseudobulk counts:", counts.values.sum())

print()
print("Groups per dataset:")

print(metadata["dataset"].value_counts())

print()
print("Migration clusters:")

print(metadata["migration_cluster"].value_counts())


##############################################################################
# SAVE
##############################################################################

counts_file = os.path.join(OUTPUT_DIR, "pseudobulk_counts.csv")

metadata_file = os.path.join(OUTPUT_DIR, "pseudobulk_metadata.csv")


counts.to_csv(counts_file)


metadata.to_csv(metadata_file, index=False)
