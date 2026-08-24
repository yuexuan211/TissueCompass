import scanpy as sc
import pandas as pd
import numpy as np

##############################################################################
# INPUT
##############################################################################

ORIGINAL_H5AD = "xenium_with_collective_migration.h5ad"

ENVIRONMENT_CSV = (
    "front_microenvironment/clustering/front_environment_clusters_all.csv"
)

OUTPUT_H5AD = (
    "front_microenvironment/xenium_with_microenvironment.h5ad"
)

##############################################################################
# COLUMN NAMES
##############################################################################

CELL_SAMPLE_COL = "dataset"
ENV_SAMPLE_COL = "dataset"

CLUSTER_COL = "migration_cluster"

MICROENVIRONMENT_COL = "microenvironment_cluster"

DIRECTION_COL = "cluster_direction_rad"

ORIGIN_X = "origin_x"
ORIGIN_Y = "origin_y"

##############################################################################
# LOAD
##############################################################################

print("=" * 80)
print("LOADING H5AD")
print("=" * 80)

cell_adata = sc.read_h5ad(
    ORIGINAL_H5AD
)

print(f"Shape: {cell_adata.shape}")
print(f"obs_names unique: {cell_adata.obs_names.is_unique}")

print("\nFirst 5 obs_names:")
for x in cell_adata.obs_names[:5]:
    print("   ", x)

##############################################################################
# IMPORTANT: PRESERVE ORIGINAL CELL IDS
##############################################################################

original_cell_ids = cell_adata.obs_names.copy()

if not original_cell_ids.is_unique:
    raise ValueError(
        "Original H5AD has duplicate obs_names. "
        "Do NOT continue until this is resolved."
    )

##############################################################################
# LOAD MICROENVIRONMENT TABLE
##############################################################################
env_df = pd.read_csv(
    ENVIRONMENT_CSV
)

print(f"Rows: {len(env_df):,}")
print("Columns:")
for col in env_df.columns:
    print("   ", col)

##############################################################################
# RENAME SAMPLE COLUMN
##############################################################################

env_df = env_df.rename(
    columns={
        ENV_SAMPLE_COL: CELL_SAMPLE_COL
    }
)

##############################################################################
# KEEP REQUIRED COLUMNS
##############################################################################

lookup = env_df[
    [
        CELL_SAMPLE_COL,
        CLUSTER_COL,
        MICROENVIRONMENT_COL,
        ORIGIN_X,
        ORIGIN_Y,
        DIRECTION_COL,
    ]
].copy()

##############################################################################
# CHECK LOOKUP DUPLICATES
##############################################################################
duplicate_lookup = lookup.duplicated(
    subset=[
        CELL_SAMPLE_COL,
        CLUSTER_COL,
    ],
    keep=False,
)

if duplicate_lookup.any():

    print(
        "WARNING: duplicate sample + migration_cluster "
        "entries detected."
    )

    print(
        lookup.loc[
            duplicate_lookup
        ].head(20)
    )

    # Keep one annotation per sample + migration cluster.
    lookup = lookup.drop_duplicates(
        subset=[
            CELL_SAMPLE_COL,
            CLUSTER_COL,
        ],
        keep="first",
    )

else:

    print(
        "No duplicate sample + migration_cluster entries."
    )

##############################################################################
# REMOVE OLD ANNOTATIONS
##############################################################################

for col in [
    MICROENVIRONMENT_COL,
    ORIGIN_X,
    ORIGIN_Y,
    DIRECTION_COL,
]:

    if col in cell_adata.obs.columns:

        cell_adata.obs = cell_adata.obs.drop(
            columns=col
        )

cell_obs = cell_adata.obs.copy()

# Explicitly preserve the original cell ID.
cell_obs["__cell_id__"] = original_cell_ids.astype(str)

##############################################################################
# MERGE
##############################################################################

print("Merging microenvironment annotations...")

merged = cell_obs.merge(
    lookup,
    on=[
        CELL_SAMPLE_COL,
        CLUSTER_COL,
    ],
    how="left",
    sort=False,
)

##############################################################################
# CHECK ROW COUNT
##############################################################################
if len(merged) != cell_adata.n_obs:

    raise ValueError(
        "MERGE CHANGED THE NUMBER OF CELLS!\n"
        f"Original: {cell_adata.n_obs:,}\n"
        f"Merged:   {len(merged):,}\n\n"
        "This usually means the lookup table contains "
        "multiple rows for the same sample + migration_cluster."
    )

##############################################################################
# CHECK CELL IDS
##############################################################################

if merged["__cell_id__"].isna().any():

    raise ValueError(
        "Some cell IDs were lost during the merge."
    )

if not merged["__cell_id__"].is_unique:

    raise ValueError(
        "Cell IDs became duplicated during the merge."
    )

##############################################################################
# RESTORE ORIGINAL INDEX
##############################################################################

merged = merged.set_index(
    "__cell_id__"
)

merged.index.name = None

##############################################################################
# CRITICAL: REORDER TO ORIGINAL H5AD ORDER
##############################################################################

merged = merged.loc[
    original_cell_ids.astype(str)
]

print("\nFirst 5 final obs_names:")

for x in merged.index[:5]:
    print("   ", x)

##############################################################################
# MATCHING STATISTICS
##############################################################################

matched = merged[
    MICROENVIRONMENT_COL
].notna().sum()

print()
print(
    f"Matched microenvironment annotation: "
    f"{matched:,} / {len(merged):,} cells"
)

print(
    f"Unmatched: "
    f"{len(merged) - matched:,}"
)

##############################################################################
# ASSIGN BACK TO ANNData
##############################################################################

cell_adata.obs = merged

##############################################################################
# FINAL AnnData CHECK
##############################################################################

print()
print("=" * 80)
print("FINAL H5AD CHECK")
print("=" * 80)

print(
    f"Shape: {cell_adata.shape}"
)

print(
    f"obs_names unique: "
    f"{cell_adata.obs_names.is_unique}"
)

print(
    f"obs_names preserved: "
    f"{cell_adata.obs_names.equals(original_cell_ids.astype(str))}"
)

print("\nFirst 5 obs_names:")

for x in cell_adata.obs_names[:5]:
    print("   ", x)

##############################################################################
# SAVE
##############################################################################
cell_adata.write_h5ad(
    OUTPUT_H5AD
)
