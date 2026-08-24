import numpy as np
import pandas as pd
import scanpy as sc

from scipy.spatial import cKDTree

##############################################################################
# INPUT / OUTPUT
##############################################################################

adata_front = sc.read_h5ad("xenium_with_collective_migration.h5ad")

adata_micro = sc.read_h5ad("front_microenvironment/xenium_with_microenvironment.h5ad")

OUTPUT_PARQUET = "front_environment_cells.parquet"

##############################################################################
# COLUMN NAMES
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
# CELL-TYPE GROUPS
##############################################################################

CELLTYPE_GROUPS = {
    "CAF": [
        "caf",
        "fibroblast",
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
# Add microenvironment_cluster to the h5ad
##############################################################################

adata_front.obs["microenvironment_cluster"] = adata_micro.obs.loc[
    adata_front.obs_names,
    "microenvironment_cluster",
].values

##############################################################################
# KEEP CELL IDS
##############################################################################
obs = adata_front.obs.copy()
obs["cell_migration_cluster"] = obs["migration_cluster"]
obs["cell_uid"] = adata_front.obs_names.astype(str)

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

front_cell_tables = []

environment_id = 0

##############################################################################
# FUNCTION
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

    cutoff = np.percentile(
        projection,
        90,
    )

    leading_cells = cluster_xy[projection >= cutoff]

    origin = leading_cells.mean(axis=0)

    ##########################################################################
    # Nearby cells
    ##########################################################################

    idx = cell_tree.query_ball_point(
        origin,
        r=RADIUS,
    )

    if len(idx) == 0:

        return pd.DataFrame()

    ##########################################################################
    # Convert to numpy
    ##########################################################################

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

        return pd.DataFrame()

    idx = idx[valid]

    coords = coords[valid]

    vectors = vectors[valid]

    distance = distance[valid]

    unit_vectors = vectors / distance[:, None]

    cosine = unit_vectors @ direction

    ##########################################################################
    # Keep only cells inside the front cone
    ##########################################################################

    keep = cosine >= COS_THRESHOLD

    if keep.sum() == 0:

        return pd.DataFrame()

    idx = idx[keep]

    coords = coords[keep]

    distance = distance[keep]

    cosine = cosine[keep]

    ##########################################################################
    # Angle relative to migration direction
    ##########################################################################

    angle_deg = np.degrees(
        np.arccos(
            np.clip(
                cosine,
                -1.0,
                1.0,
            )
        )
    )

    ##########################################################################
    # Extract cell metadata
    ##########################################################################

    front_cells = cells.iloc[idx].copy()
    cluster_micro = cluster["microenvironment_cluster"].dropna()

    if len(cluster_micro) > 0:

        environment_microenvironment = (
            cluster_micro.mode().iloc[0]
        )

    else:

        environment_microenvironment = np.nan


    # Assign this migration-cluster-level label to every front cell
    front_cells["environment_microenvironment_cluster"] = (
        environment_microenvironment
    )
    ##########################################################################
    # Cluster-level metadata
    ##########################################################################

    front_cells["environment_id"] = environment_id

    front_cells["dataset"] = dataset

    front_cells["environment_migration_cluster"] = cluster[CLUSTER_COL].iloc[0]

    front_cells["cluster_direction_rad"] = theta

    front_cells["origin_x"] = origin[0]

    front_cells["origin_y"] = origin[1]

    front_cells["migration_cluster_n_cells"] = len(cluster)

    front_cells["n_front_cone_cells"] = len(front_cells)
    ##########################################################################
    # Geometry
    ##########################################################################

    front_cells["distance_pixels"] = distance

    front_cells["distance_um"] = distance * PIXEL_SIZE

    front_cells["cosine"] = cosine

    front_cells["angle_deg"] = angle_deg

    ##########################################################################
    # Cell type group
    ##########################################################################

    front_cells["cell_type_group"] = (
        front_cells[CELLTYPE_COL].map(CELLTYPE_MAP).fillna("Other")
    )

    ##########################################################################
    # Keep useful columns
    ##########################################################################

    keep_columns = [
        "environment_id",
        "dataset",
        "environment_migration_cluster",
        "cell_migration_cluster",
        "environment_microenvironment_cluster",
        "cluster_direction_rad",
        "origin_x",
        "origin_y",
        "n_front_cone_cells",
        "migration_cluster_n_cells",
        "cell_uid",
        CELLTYPE_COL,
        "cell_type_group",
        X_COL,
        Y_COL,
        "distance_pixels",
        "distance_um",
        "cosine",
        "angle_deg",
    ]

    return front_cells[keep_columns]

##############################################################################
# SAMPLE LOOP
##############################################################################

for dataset in sorted(collective_cells[SAMPLE_COL].unique()):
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
    # All cells from this sample
    ##########################################################################

    sample_cells = obs[
        (obs[SAMPLE_COL] == dataset) & (obs[CELLTYPE_COL] != "unknown")
    ].copy()

    if len(sample_cells) == 0:

        print("No cells.")

        continue

    ##########################################################################
    # KDTree
    ##########################################################################

    cell_xy = sample_cells[[X_COL, Y_COL]].to_numpy()

    cell_tree = cKDTree(cell_xy)

    ##########################################################################
    # Process migration clusters
    ##########################################################################

    for cluster_name, cluster in sample_clusters.groupby(
        CLUSTER_COL,
        observed=False,
    ):

        front_cells = build_cluster_environment(
            cluster=cluster,
            cell_tree=cell_tree,
            cell_xy=cell_xy,
            cells=sample_cells,
            dataset=dataset,
            environment_id=environment_id,
        )

        if len(front_cells) > 0:

            front_cell_tables.append(front_cells)

        environment_id += 1


##############################################################################
# CONCATENATE ALL FRONT CELLS
##############################################################################
if len(front_cell_tables) == 0:

    raise RuntimeError("No front cells were found.")

front_cells = pd.concat(
    front_cell_tables,
    ignore_index=True,
)

##############################################################################
# OPTIONAL: SORT FOR EASIER DOWNSTREAM ANALYSIS
##############################################################################

front_cells = front_cells.sort_values(
    [
        "dataset",
        "environment_migration_cluster",
        "environment_id",
        "distance_um",
    ]
).reset_index(drop=True)

##############################################################################
# SAVE
##############################################################################
front_cells.to_parquet(
    OUTPUT_PARQUET,
    index=False,
)
