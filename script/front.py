##############################################################################
# IMPORTS
##############################################################################
import os
import numpy as np
import pandas as pd
import scanpy as sc

from scipy.spatial import cKDTree

##############################################################################
# INPUT
##############################################################################

H5AD = "xenium_with_collective_migration.h5ad"

OUTPUT_DIR = "front_microenvironment"

os.makedirs(OUTPUT_DIR, exist_ok=True)

##############################################################################
# PARAMETERS
##############################################################################

SAMPLE_COL = "dataset"

CELLTYPE_COL = "cell_type_clean"

CLUSTER_COL = "migration_cluster"

COLLECTIVE_COL = "collective_migration"

DIRECTION_COL = "cluster_direction_rad"

X_COL = "global_x"

Y_COL = "global_y"

TUMOR_PREFIX = "tumor"

##############################################################################
# GEOMETRY
##############################################################################

PIXEL_SIZE = 0.2125

RADIUS_UM = 200.0

RADIUS = RADIUS_UM / PIXEL_SIZE

HALF_ANGLE = np.deg2rad(22.5)

COS_THRESHOLD = np.cos(HALF_ANGLE)

##############################################################################
# LOAD H5AD
##############################################################################
adata = sc.read_h5ad(H5AD)
obs = adata.obs.copy()

##############################################################################
# KEEP VALID COORDINATES
##############################################################################

obs = obs[
    obs[X_COL].notna()
    & obs[Y_COL].notna()
    & np.isfinite(obs[X_COL])
    & np.isfinite(obs[Y_COL])
].copy()

##############################################################################
# STANDARDIZE CELL TYPE
##############################################################################

obs[CELLTYPE_COL] = obs[CELLTYPE_COL].astype(str).str.lower()

##############################################################################
# COLLECTIVE TUMOR CELLS
##############################################################################

tumor_mask = obs[CELLTYPE_COL].str.startswith(TUMOR_PREFIX)

collective_cells = obs[tumor_mask & obs[COLLECTIVE_COL]].copy()

##############################################################################
# STORAGE
##############################################################################

environment_rows = []

environment_id = 0

##############################################################################
# BUILD FRONT ENVIRONMENT
##############################################################################
def build_cluster_environment(
    cluster,
    cell_tree,
    cell_xy,
    cells,
    dataset,
    environment_id,
):

    ##########################################################################
    # Cluster centroid
    ##########################################################################

    centroid = cluster[[X_COL, Y_COL]].mean().to_numpy()

    ##########################################################################
    # Migration direction
    ##########################################################################

    theta = cluster[DIRECTION_COL].iloc[0]

    direction = np.array(
        [
            np.cos(theta),
            np.sin(theta),
        ]
    )

    ##########################################################################
    # Leading edge
    ##########################################################################

    cluster_xy = cluster[[X_COL, Y_COL]].to_numpy()

    projection = (cluster_xy - centroid) @ direction

    cutoff = np.percentile(projection, 90)

    leading_cells = cluster_xy[projection >= cutoff]

    origin = leading_cells.mean(axis=0)

    ##########################################################################
    # Nearby cells
    ##########################################################################

    idx = cell_tree.query_ball_point(
        origin,
        r=RADIUS,
    )

    ##########################################################################
    # Metadata
    ##########################################################################

    front_env = {
        "environment_id": environment_id,
        "dataset": dataset,
        "migration_cluster": cluster[CLUSTER_COL].iloc[0],
        "cluster_direction_rad": theta,
        "origin_x": origin[0],
        "origin_y": origin[1],
        "migration_cluster_n_cells": len(cluster),
    }

    if len(idx) == 0:
        return front_env

    idx = np.asarray(idx)

    coords = cell_xy[idx]

    ##########################################################################
    # Geometry
    ##########################################################################

    vectors = coords - origin

    distance = np.linalg.norm(
        vectors,
        axis=1,
    )

    valid = distance > 0

    if valid.sum() == 0:
        return front_env

    idx = idx[valid]

    coords = coords[valid]

    distance = distance[valid]

    vectors = vectors[valid]

    unit_vectors = vectors / distance[:, None]

    cosine = unit_vectors @ direction

    ##########################################################################
    # Candidate cells
    ##########################################################################

    candidate = pd.DataFrame(
        {
            "cell_type_clean": (
                cells.iloc[idx][CELLTYPE_COL].map(CELLTYPE_MAP).fillna("Other").values
            ),
            "distance": distance,
            "cosine": cosine,
        }
    )

    ##########################################################################
    # Keep only front cone
    ##########################################################################

    front = candidate[candidate["cosine"] >= COS_THRESHOLD].copy()

    if len(front) == 0:
        return front_env

    ##########################################################################
    # Cell-type composition (proportions)
    ##########################################################################

    proportions = front["cell_type_clean"].value_counts(normalize=True)

    for cell_type, prop in proportions.items():

        front_env[cell_type] = prop

    return front_env


##############################################################################
# CELL-TYPE GROUPS
##############################################################################

CELLTYPE_GROUPS = {
    "CAF": [
        "fibroblast",
        "caf",
    ],
    "B": [
        "plasma",
        "b",
    ],
    "T": [
        "t",
        "dc",
    ],
    "Vascular": [
        "endothelial",
    ],
    "Macrophage": [
        "macrophage",
    ],
    "Tumor": [
        "tumor",
    ],
}
##############################################################################
# LOOKUP
##############################################################################

CELLTYPE_MAP = {}

for group, members in CELLTYPE_GROUPS.items():

    for member in members:

        CELLTYPE_MAP[member] = group


##############################################################################
# SAMPLE LOOP
##############################################################################

for dataset in sorted(collective_cells[SAMPLE_COL].unique()):

    print("=" * 80)
    print(f"Processing {dataset}")

    ##########################################################################
    # Migration clusters from this sample
    ##########################################################################

    sample_clusters = collective_cells[
        (collective_cells[SAMPLE_COL] == dataset)
        & (collective_cells[CLUSTER_COL] != "-1")
    ].copy()

    if len(sample_clusters) == 0:

        print("No migration clusters.")

        continue

    sample_clusters[CLUSTER_COL] = (
        sample_clusters[CLUSTER_COL].astype("category").cat.remove_unused_categories()
    )

    ##########################################################################
    # Cells used to define the microenvironment
    ##########################################################################
    sample_cells = obs[
        (obs[SAMPLE_COL] == dataset) & (obs[CELLTYPE_COL] != "unknown")
    ].copy()

    if len(sample_cells) == 0:

        print("No cells.")

        continue

    ##########################################################################
    # Build KDTree
    ##########################################################################

    cell_xy = sample_cells[[X_COL, Y_COL]].to_numpy()

    cell_tree = cKDTree(cell_xy)

    ##########################################################################
    # Process each migration cluster
    ##########################################################################

    for cluster_name, cluster in sample_clusters.groupby(
        CLUSTER_COL,
        observed=False,
    ):

        front_env = build_cluster_environment(
            cluster=cluster,
            cell_tree=cell_tree,
            cell_xy=cell_xy,
            cells=sample_cells,
            dataset=dataset,
            environment_id=environment_id,
        )

        environment_rows.append(front_env)

        environment_id += 1

    print(f"Finished {dataset}")

##############################################################################
# BUILD DATAFRAME
##############################################################################

environment_df = pd.DataFrame(environment_rows)

##############################################################################
# REPLACE MISSING CELL TYPES WITH ZERO
##############################################################################

environment_df = environment_df.fillna(0)

##############################################################################
# METADATA COLUMNS
##############################################################################

metadata_cols = [
    "environment_id",
    "dataset",
    "migration_cluster",
    "cluster_direction_rad",
    "origin_x",
    "origin_y",
    "migration_cluster_n_cells",
]

##############################################################################
# GENE COLUMNS -> CELL-TYPE COLUMNS
##############################################################################

celltype_columns = [c for c in environment_df.columns if c not in metadata_cols]

##############################################################################
# ORDER COLUMNS
##############################################################################

environment_df = environment_df[metadata_cols + sorted(celltype_columns)]

##############################################################################
# SAVE
##############################################################################

output_file = os.path.join(
    OUTPUT_DIR,
    "front_environment_celltype.csv",
)

environment_df.to_csv(
    output_file,
    index=False,
)
