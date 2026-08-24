import os
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib as mpl

# ============================================================
# Matplotlib
# ============================================================
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Arial"

# ============================================================
# Input / Output
# ============================================================
H5AD_FILE = "front_microenvironment/xenium_with_microenvironment.h5ad"
OUTPUT_DIR = "microenvironment_direction_plots"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Columns
# ============================================================
CELLTYPE_COL = "cell_type_clean"
DATASET_COL = "dataset"

MICROENVIRONMENT_COL = "microenvironment_cluster"

DIRECTION_COL = "cluster_direction_rad"

ORIGIN_X = "origin_x"
ORIGIN_Y = "origin_y"

X_COL = "global_x"
Y_COL = "global_y"

# ============================================================
# Plot settings
# ============================================================

BACKGROUND_COLOR = "#808080"

CLUSTER_COLORS = {
    "0": "#267ab6",
    "1": "#f58020",
    "2": "#d52f29",
    "3": "#32a248",
    "Tumor": "#4D4D5C",
}

GROUP_COLORS = {
    "fibroblast": "#FBCDCC",
    "t": "#DAEFEC",
    "b": "#DAEDD7",
    "macrophage": "#EFCBE1",
    "endothelial": "#fbf5af",
}

POINT_SIZE = 0.2
GROUP_POINT_SIZE = 1.0

ARROW_LENGTH = 450
ARROW_WIDTH = 0.0025

# ============================================================
print("Loading h5ad...")
adata = sc.read_h5ad(H5AD_FILE)

obs = adata.obs.copy()

datasets = sorted(obs[DATASET_COL].astype(str).unique())

print(f"Datasets: {len(datasets)}")

# ============================================================
for dataset in datasets:

    print("=" * 60)
    print(dataset)

    df = obs[
        obs[DATASET_COL].astype(str) == dataset
    ].copy()

    tumor = df[
        df[CELLTYPE_COL] == "tumor"
    ].copy()

    fig, ax = plt.subplots(figsize=(10, 10))

    # --------------------------------------------------------
    # Background tumor cells
    # --------------------------------------------------------

    ax.scatter(
        tumor[X_COL],
        tumor[Y_COL],
        s=POINT_SIZE,
        color=BACKGROUND_COLOR,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )

    # --------------------------------------------------------
    # Selected cell_type_group
    # --------------------------------------------------------

    for group, color in GROUP_COLORS.items():

        sub = df[
            df[CELLTYPE_COL] == group
        ]

        print(f"{group}: {len(sub)}")

        if len(sub) == 0:
            continue

        ax.scatter(
            sub[X_COL],
            sub[Y_COL],
            s=GROUP_POINT_SIZE,
            color=color,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    # --------------------------------------------------------
    # Migration arrows
    # --------------------------------------------------------

    total = 0

    tumor = tumor.copy()

    for cluster, color in CLUSTER_COLORS.items():

        sub = tumor[
            tumor[MICROENVIRONMENT_COL].astype(str) == cluster
        ].copy()

        sub = sub.dropna(
            subset=[
                ORIGIN_X,
                ORIGIN_Y,
                DIRECTION_COL,
            ]
        )

        print(f"Cluster {cluster}: {len(sub)}")

        if len(sub) == 0:
            continue

        total += len(sub)

        dx = np.cos(
            sub[DIRECTION_COL].values
        ) * ARROW_LENGTH

        dy = np.sin(
            sub[DIRECTION_COL].values
        ) * ARROW_LENGTH

        ax.quiver(
            sub[ORIGIN_X],
            sub[ORIGIN_Y],
            dx,
            dy,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=color,
            width=ARROW_WIDTH,
            headwidth=4,
            headlength=5,
            headaxislength=4.5,
            zorder=5,
        )

    print(f"Total arrows: {total}")

    # --------------------------------------------------------
    # Formatting
    # --------------------------------------------------------

    ax.set_title(dataset, fontsize=18)

    ax.set_aspect("equal")

    ax.invert_yaxis()

    ax.set_xticks([])
    ax.set_yticks([])

    for s in ax.spines.values():
        s.set_visible(False)

    plt.tight_layout()

    pdf_file = os.path.join(
        OUTPUT_DIR,
        f"{dataset}_microenvironment_direction.pdf",
    )

    png_file = os.path.join(
        OUTPUT_DIR,
        f"{dataset}_microenvironment_direction.png",
    )

    plt.savefig(
        pdf_file,
        bbox_inches="tight",
    )

    plt.savefig(
        png_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

print("Done.")
