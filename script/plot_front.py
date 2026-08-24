import os
import re
import numpy as np
import pandas as pd
import scanpy as sc

import matplotlib as mpl

# Editable PDF text
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Arial"

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

##############################################################################
# INPUT
##############################################################################

H5AD = "front_microenvironment/" "xenium_with_microenvironment.h5ad"


##############################################################################
# OUTPUT
##############################################################################

OUTPUT_DIR = "front_microenvironment/" "visualization"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)


##############################################################################
# SAMPLES
##############################################################################

SAMPLES = [
    "GSM_ovarian_ff",
    "GSM_ov",
]


##############################################################################
# COLUMN NAMES
##############################################################################

SAMPLE_COL = "dataset"

CELLTYPE_COL = "cell_type_clean"

MIGRATION_CLUSTER_COL = "migration_cluster"

MICROENVIRONMENT_COL = "microenvironment_cluster"

DIRECTION_COL = "cluster_direction_rad"

ORIGIN_X = "origin_x"
ORIGIN_Y = "origin_y"

X_COL = "global_x"
Y_COL = "global_y"


##############################################################################
# GEOMETRY
##############################################################################

PIXEL_SIZE_UM = 0.2125

# Front cone radius
RADIUS_UM = 200.0

RADIUS_PX = RADIUS_UM / PIXEL_SIZE_UM

# Total front cone = 45 degrees
# Therefore +/- 22.5 degrees from migration direction
HALF_ANGLE_DEG = 22.5

HALF_ANGLE_RAD = np.deg2rad(HALF_ANGLE_DEG)

COS_THRESHOLD = np.cos(HALF_ANGLE_RAD)


##############################################################################
# CELL TYPE COLORS
##############################################################################
CELLTYPE_COLORS = {
    "caf": "#fbcccb",
    "plasma": "#daedd7",
    "b": "#daedd7",
    "t": "#d9efec",
    "dc": "#d9efec",
    "macrophage": "#efcbe1",
    "mast": "#efcbe1",
    "endothelial": "#fbf5af",
}

CELLTYPE_LABELS = {
    "caf": "CAF",
    "plasma": "B_Plasma",
    "b": "B_Plasma",
    "t": "T_DC",
    "dc": "T_DC",
    "mast": "Macrophage",
    "macrophage": "Macrophage",
    "endothelial": "Vascular",
}


##############################################################################
# PLOT PARAMETERS
##############################################################################

FIGSIZE = (4, 2)

# Tumor cells
TUMOR_SIZE = 20
TUMOR_ALPHA = 0.65
TUMOR_COLOR = "gray"

# Front non-tumor cells
FRONT_SIZE = 25
FRONT_ALPHA = 0.95

# Migration arrow
ARROW_COLOR = "red"

# Visual length of red migration arrow
RED_ARROW_FRACTION = 0.20

# Origin
ORIGIN_SIZE = 45

# Tumor cell direction arrows
TUMOR_ARROW_COLOR = "#b2d56c"

# Visual length of tumor cell direction arrows
TUMOR_ARROW_FRACTION = 0.06

TUMOR_ARROW_HEAD_WIDTH = 10


##############################################################################
# HELPER FUNCTIONS
##############################################################################


def clean_string_series(series):

    return series.astype("string").str.strip()


def safe_filename(value):

    value = str(value)

    value = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        value,
    )

    return value


def get_first_valid_value(series):

    values = pd.to_numeric(
        series,
        errors="coerce",
    )

    values = values[np.isfinite(values)]

    if len(values) == 0:

        return None

    return float(values.iloc[0])


##############################################################################
# LOAD H5AD
##############################################################################
adata = sc.read_h5ad(H5AD)

obs = adata.obs.copy()

##############################################################################
# CHECK REQUIRED COLUMNS
##############################################################################

required_columns = [
    SAMPLE_COL,
    CELLTYPE_COL,
    MIGRATION_CLUSTER_COL,
    MICROENVIRONMENT_COL,
    DIRECTION_COL,
    ORIGIN_X,
    ORIGIN_Y,
    X_COL,
    Y_COL,
    "direction_rad",
]

missing = [col for col in required_columns if col not in obs.columns]

if len(missing) > 0:

    raise ValueError(
        "Missing required columns:\n" + "\n".join("    " + str(x) for x in missing)
    )


##############################################################################
# STANDARDIZE
##############################################################################

obs[SAMPLE_COL] = clean_string_series(obs[SAMPLE_COL])

obs[CELLTYPE_COL] = clean_string_series(obs[CELLTYPE_COL]).str.lower()

obs[MIGRATION_CLUSTER_COL] = clean_string_series(obs[MIGRATION_CLUSTER_COL])

obs[MICROENVIRONMENT_COL] = clean_string_series(obs[MICROENVIRONMENT_COL])

##############################################################################
# NUMERIC COORDINATES
##############################################################################

obs[X_COL] = pd.to_numeric(
    obs[X_COL],
    errors="coerce",
)

obs[Y_COL] = pd.to_numeric(
    obs[Y_COL],
    errors="coerce",
)


##############################################################################
# REMOVE CELLS WITH INVALID COORDINATES
##############################################################################

obs = obs[
    obs[X_COL].notna()
    & obs[Y_COL].notna()
    & np.isfinite(obs[X_COL])
    & np.isfinite(obs[Y_COL])
].copy()


##############################################################################
# PROCESS EACH SAMPLE
##############################################################################

for sample in SAMPLES:

    ##########################################################################
    # SAMPLE
    ##########################################################################

    sample_obs = obs[obs[SAMPLE_COL] == sample].copy()

    print("Total cells in sample: {:,}".format(len(sample_obs)))

    if len(sample_obs) == 0:

        print("No cells found.")

        continue

    ##########################################################################
    # SAMPLE OUTPUT DIRECTORY
    ##########################################################################

    sample_dir = os.path.join(
        OUTPUT_DIR,
        sample,
    )

    os.makedirs(
        sample_dir,
        exist_ok=True,
    )

    ##########################################################################
    # ONLY MICROENVIRONMENT CLUSTERS 0 AND 1
    ##########################################################################

    microenv = sample_obs[
        sample_obs[MICROENVIRONMENT_COL].isin(["0", "1", "2", "3"])
    ].copy()

    if len(microenv) == 0:

        print("No microenvironment clusters 0 or 1.")

        continue

    ##########################################################################
    # LOOP OVER MICROENVIRONMENT CLUSTER 0 AND 1
    ##########################################################################

    for micro_cluster in [
        "0",
        "1",
        "2",
        "3",
    ]:

        ######################################################################
        # CELLS IN THIS MICROENVIRONMENT
        ######################################################################

        microenv_cells = microenv[
            microenv[MICROENVIRONMENT_COL] == micro_cluster
        ].copy()

        if len(microenv_cells) == 0:

            print("No cells.")

            continue

        ######################################################################
        # CREATE CLUSTER-SPECIFIC FOLDER
        ######################################################################

        cluster_dir = os.path.join(
            sample_dir,
            "cluster" + micro_cluster,
        )

        os.makedirs(
            cluster_dir,
            exist_ok=True,
        )

        ######################################################################
        # MIGRATION CLUSTERS PRESENT IN THIS MICROENVIRONMENT
        ######################################################################

        migration_clusters = microenv_cells[MIGRATION_CLUSTER_COL].dropna().unique()

        ######################################################################
        # SORT MIGRATION CLUSTERS
        ######################################################################

        def cluster_sort_key(x):

            x = str(x)

            try:
                return (
                    0,
                    int(x),
                )

            except ValueError:

                return (
                    1,
                    x,
                )

        migration_clusters = sorted(
            migration_clusters,
            key=cluster_sort_key,
        )

        ######################################################################
        # LOOP THROUGH MIGRATION CLUSTERS
        ######################################################################

        for migration_cluster in migration_clusters:

            migration_cluster = str(migration_cluster)

            ##################################################################
            # SKIP INVALID
            ##################################################################

            if migration_cluster in [
                "-1",
                "nan",
                "None",
                "<NA>",
            ]:

                continue

            print()
            print("Migration cluster: {}".format(migration_cluster))

            cluster_cells = sample_obs[
                sample_obs[MIGRATION_CLUSTER_COL] == migration_cluster
            ].copy()

            ##################################################################
            # ALL TUMOR CELLS
            ##################################################################

            tumor = cluster_cells[
                cluster_cells[CELLTYPE_COL].str.startswith(
                    "tumor",
                    na=False,
                )
            ].copy()

            print("  Total migration-cluster cells: {:,}".format(len(cluster_cells)))

            print("  ALL tumor cells plotted: {:,}".format(len(tumor)))

            ##################################################################
            # NO TUMOR
            ##################################################################

            if len(tumor) == 0:

                print("  No tumor cells. Skipping.")

                continue

            ##################################################################
            # GET ORIGIN AND DIRECTION
            ##################################################################

            origin_x = get_first_valid_value(tumor[ORIGIN_X])

            origin_y = get_first_valid_value(tumor[ORIGIN_Y])

            theta = get_first_valid_value(tumor[DIRECTION_COL])

            ##################################################################
            # CHECK ORIGIN / DIRECTION
            ##################################################################

            if origin_x is None or origin_y is None or theta is None:

                print("  Missing origin or direction. Skipping.")

                continue

            ##################################################################
            # ALL SAMPLE CELLS ARE FRONT CANDIDATES
            ##################################################################

            candidate = sample_obs[
                [
                    X_COL,
                    Y_COL,
                    CELLTYPE_COL,
                ]
            ].copy()

            ##################################################################
            # VECTORS FROM ORIGIN
            ##################################################################

            candidate_coords = candidate[
                [
                    X_COL,
                    Y_COL,
                ]
            ].to_numpy(dtype=float)

            origin = np.array(
                [
                    origin_x,
                    origin_y,
                ],
                dtype=float,
            )

            vectors = candidate_coords - origin

            ##################################################################
            # DISTANCE
            ##################################################################

            distance = np.linalg.norm(
                vectors,
                axis=1,
            )

            ##################################################################
            # REMOVE ORIGIN ITSELF
            ##################################################################

            valid = distance > 0

            candidate = candidate.iloc[np.where(valid)[0]].copy()

            vectors = vectors[valid]

            distance = distance[valid]

            ##################################################################
            # WITHIN 200 UM
            ##################################################################

            within_radius = distance <= RADIUS_PX

            candidate = candidate[within_radius].copy()

            vectors = vectors[within_radius]

            distance = distance[within_radius]

            ##################################################################
            # FRONT CELLS
            ##################################################################

            if len(candidate) == 0:

                front_non_tumor = candidate.copy()

            else:

                ################################################################
                # DIRECTION VECTOR
                ################################################################

                direction_vector = np.array(
                    [
                        np.cos(theta),
                        np.sin(theta),
                    ],
                    dtype=float,
                )

                ################################################################
                # UNIT VECTORS
                ################################################################

                unit_vectors = vectors / distance[:, None]

                ################################################################
                # COSINE
                ################################################################

                cosine = unit_vectors @ direction_vector

                ################################################################
                # FRONT CONE
                ################################################################

                front = candidate[cosine >= COS_THRESHOLD].copy()

                ################################################################
                # REMOVE TUMOR FROM FRONT
                ################################################################

                front_non_tumor = front[
                    ~front[CELLTYPE_COL].str.startswith(
                        "tumor",
                        na=False,
                    )
                ].copy()

                ################################################################
                # ONLY REQUESTED TYPES
                ################################################################

                front_non_tumor = front_non_tumor[
                    front_non_tumor[CELLTYPE_COL].isin(CELLTYPE_COLORS.keys())
                ].copy()

            ##################################################################
            # REPORT
            ##################################################################

            print("  Front non-tumor cells: {:,}".format(len(front_non_tumor)))

            ##################################################################
            # CREATE FIGURE
            ##################################################################

            fig, ax = plt.subplots(figsize=FIGSIZE)

            ##################################################################
            # ALL TUMOR CELLS
            #
            # GREY + STRONGER OPACITY
            ##################################################################

            ax.scatter(
                tumor[X_COL],
                tumor[Y_COL],
                s=TUMOR_SIZE,
                color=TUMOR_COLOR,
                alpha=TUMOR_ALPHA,
                linewidths=0,
                rasterized=True,
                label="Tumor",
                zorder=1,
            )

            ##################################################################
            # TUMOR CELL DIRECTION ARROWS
            ##################################################################

            tumor_range = max(
                tumor[X_COL].max() - tumor[X_COL].min(),
                tumor[Y_COL].max() - tumor[Y_COL].min(),
            )

            tumor_arrow_length = (
                tumor_range
                * TUMOR_ARROW_FRACTION
            )

            tumor_direction = pd.to_numeric(
                tumor["direction_rad"],
                errors="coerce",
            )

            valid_direction = (
                tumor_direction.notna()
                & np.isfinite(tumor_direction)
            )

            tumor_arrow_x = tumor.loc[
                valid_direction,
                X_COL,
            ].to_numpy(dtype=float)

            tumor_arrow_y = tumor.loc[
                valid_direction,
                Y_COL,
            ].to_numpy(dtype=float)

            tumor_theta = tumor_direction.loc[
                valid_direction
            ].to_numpy(dtype=float)

            tumor_dx = (
                tumor_arrow_length
                * np.cos(tumor_theta)
            )

            tumor_dy = (
                tumor_arrow_length
                * np.sin(tumor_theta)
            )

            ax.quiver(
                tumor_arrow_x,
                tumor_arrow_y,
                tumor_dx,
                tumor_dy,
                angles="xy",
                scale_units="xy",
                scale=1,
                color=TUMOR_ARROW_COLOR,
                width=0.008,
                headwidth=TUMOR_ARROW_HEAD_WIDTH,
                headlength=15,
                headaxislength=7,
                alpha=0.9,
                zorder=10,
                rasterized=True,
            )

            ##################################################################
            # FRONT CELL TYPES
            ##################################################################

            plotted_types = []

            for cell_type in CELLTYPE_COLORS:

                cells = front_non_tumor[front_non_tumor[CELLTYPE_COL] == cell_type]

                if len(cells) == 0:

                    continue

                ax.scatter(
                    cells[X_COL],
                    cells[Y_COL],
                    s=FRONT_SIZE,
                    color=CELLTYPE_COLORS[cell_type],
                    alpha=FRONT_ALPHA,
                    linewidths=0,
                    rasterized=True,
                    label=CELLTYPE_LABELS[cell_type],
                    zorder=5,
                )

                plotted_types.append(CELLTYPE_LABELS[cell_type])

            ##################################################################
            # RED ARROW
            ##################################################################

            x_range = tumor[X_COL].max() - tumor[X_COL].min()

            y_range = tumor[Y_COL].max() - tumor[Y_COL].min()

            arrow_length = (
                max(x_range, y_range)
                * RED_ARROW_FRACTION
            )

            dx = arrow_length * np.cos(theta)

            dy = arrow_length * np.sin(theta)

            arrow = FancyArrowPatch(
                (
                    origin_x,
                    origin_y,
                ),
                (
                    origin_x + dx,
                    origin_y + dy,
                ),
                arrowstyle="-|>",
                mutation_scale=20,
                linewidth=3.0,
                color=ARROW_COLOR,
                zorder=20,
            )

            ax.add_patch(arrow)

            ##################################################################
            # ORIGIN
            ##################################################################

            ax.scatter(
                [origin_x],
                [origin_y],
                s=ORIGIN_SIZE,
                color=ARROW_COLOR,
                edgecolor="white",
                linewidth=0.8,
                zorder=21,
            )

            ##################################################################
            # EQUAL ASPECT
            ##################################################################

            ax.set_aspect(
                "equal",
                adjustable="box",
            )

            ##################################################################
            # REMOVE TOP / RIGHT SPINES
            ##################################################################

            ax.set_axis_off()

            ##################################################################
            # OUTPUT FILENAME
            ##################################################################

            safe_sample = safe_filename(sample)

            safe_migration = safe_filename(migration_cluster)

            output_file = os.path.join(
                cluster_dir,
                safe_sample
                + "_microenvironment_"
                + micro_cluster
                + "_migration_cluster_"
                + safe_migration
                + ".png",
            )

            ##################################################################
            # SAVE
            ##################################################################

            plt.tight_layout(
                rect=[
                    0,
                    0,
                    0.82,
                    1,
                ]
            )

            plt.savefig(
                output_file,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)
