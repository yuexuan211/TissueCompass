import os
import warnings

import numpy as np
import pandas as pd
import scanpy as sc

import matplotlib.pyplot as plt

from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore")

# =========================================================
# INPUT
# =========================================================

H5AD_PATH = "adata/combined.h5ad"

OUTPUT_H5AD = (
    "tumor_with_migration_clusters.h5ad"
)

SAMPLE_COL = "dataset"
OUTPUT_DIR = "tumor_collective_migration"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)
# =========================================================
# PARAMETERS
# =========================================================

MIN_RADIUS = 100
MAX_RADIUS = 500

K_NEIGHBORS = 15

POLAR_ALIGNMENT_THRESHOLD = 0.9

MIN_CLUSTER_SIZE = 10

MIN_CLUSTER_STRENGTH = 0.6
MIN_CLUSTER_SCORE = 2.0

P_THRESHOLD = 0.05

# =========================================================
# LOAD
# =========================================================

print("Loading h5ad...")

adata = sc.read_h5ad(H5AD_PATH)

# Initialize output column
adata.obs["migration_cluster"] = "-1"
adata.obs["polar_cluster"] = -1
adata.obs["cluster_direction_rad"] = np.nan
adata.obs["cluster_direction_deg"] = np.nan
adata.obs["cluster_strength"] = np.nan
adata.obs["cluster_p_value"] = np.nan
adata.obs["cluster_n_cells"] = np.nan

obs = adata.obs.copy()

# =========================================================
# FILTER
# =========================================================

# Keep all cell types that start with "tumor"
obs = obs[
    obs["cell_type"]
    .astype(str)
    .str.startswith("tumor")
].copy()

print("\nTumor types found:")
print(obs["cell_type"].unique())

# Keep polarized cells only
obs = obs[
    obs["is_polarized"] == True
].copy()

obs = obs.dropna(
    subset=[
        "direction_rad",
        "global_x",
        "global_y"
    ]
)

print(f"\nTotal polarized tumor cells: {len(obs)}")

# =========================================================
# RAYLEIGH TEST
# =========================================================

def rayleigh_test(theta):

    n = len(theta)

    if n < 2:
        return np.nan, np.nan

    C = np.sum(np.cos(theta))
    S = np.sum(np.sin(theta))

    R = np.sqrt(C**2 + S**2)

    R_bar = R / n

    Z = n * (R_bar ** 2)

    if n < 50:

        p = np.exp(-Z) * (

            1

            + (2 * Z - Z**2) / (4 * n)

            - (
                24 * Z
                - 132 * Z**2
                + 76 * Z**3
                - 9 * Z**4
            ) / (288 * n**2)
        )

    else:

        p = np.exp(-Z)

    return R_bar, np.clip(p, 0, 1)


# =========================================================
# CLUSTER SCORE
# =========================================================

def cluster_score(strength, n_cells):

    return strength * np.sqrt(n_cells)


# =========================================================
# ADAPTIVE RADIUS
# =========================================================

def compute_local_radius(coords):

    tree = cKDTree(coords)

    dists, _ = tree.query(
        coords,
        k=K_NEIGHBORS + 1
    )

    kth = dists[:, -1]

    kth = np.clip(
        kth,
        MIN_RADIUS,
        MAX_RADIUS
    )

    return kth


# =========================================================
# DETECT CLUSTERS
# =========================================================

def detect_clusters(coords, theta):

    n = len(coords)

    local_radius = compute_local_radius(coords)

    tree = cKDTree(coords)

    rows = []
    cols = []

    # =====================================================
    # BUILD GRAPH
    # =====================================================

    for i in range(n):

        radius = local_radius[i]

        neighbors = tree.query_ball_point(
            coords[i],
            r=radius
        )

        for j in neighbors:

            if i >= j:
                continue

            similarity = np.cos(
                theta[i] - theta[j]
            )

            if similarity > POLAR_ALIGNMENT_THRESHOLD:

                rows.append(i)
                cols.append(j)

                rows.append(j)
                cols.append(i)

    graph = coo_matrix(

        (
            np.ones(len(rows)),
            (rows, cols)
        ),

        shape=(n, n)
    )

    n_components, labels = connected_components(
        graph,
        directed=False
    )

    final_labels = np.full(
        n,
        -1,
        dtype=int
    )

    cluster_id = 0

    # =====================================================
    # FILTER SMALL COMPONENTS
    # =====================================================

    for comp in range(n_components):

        idx = np.where(
            labels == comp
        )[0]

        if len(idx) < MIN_CLUSTER_SIZE:
            continue

        final_labels[idx] = cluster_id

        cluster_id += 1

    return final_labels


# =========================================================
# SUMMARIZE CLUSTERS
# =========================================================

def summarize_clusters(sub, cluster_col):

    rows = []

    unique_clusters = sorted(

        [
            x
            for x in sub[cluster_col].unique()
            if x != -1
        ]
    )

    for clust in unique_clusters:

        csub = sub[
            sub[cluster_col] == clust
        ]

        theta = csub[
            "direction_rad"
        ].values

        n_cells = len(csub)

        strength, pval = rayleigh_test(theta)

        mx = np.mean(np.cos(theta))
        my = np.mean(np.sin(theta))

        mean_angle = np.arctan2(
            my,
            mx
        )

        score = cluster_score(
            strength,
            n_cells
        )

        significant = (

            (strength >= MIN_CLUSTER_STRENGTH)
            and
            (score >= MIN_CLUSTER_SCORE)
            and
            (pval < P_THRESHOLD)

        )

        rows.append({

            "cluster_id": clust,
            "n_cells": n_cells,
            "strength": strength,
            "score": score,
            "p_value": pval,
            "significant": significant,
            "mean_x": csub["global_x"].mean(),
            "mean_y": csub["global_y"].mean(),
            "direction_rad": mean_angle,
            "direction_deg": np.degrees(mean_angle)

        })

    columns = [
        "cluster_id",
        "n_cells",
        "strength",
        "score",
        "p_value",
        "significant",
        "mean_x",
        "mean_y",
        "direction_rad",
        "direction_deg",
    ]

    return pd.DataFrame(rows, columns=columns)


# =========================================================
# PROCESS SAMPLES
# =========================================================

for sample, sample_df in obs.groupby(
    SAMPLE_COL,
    observed=False
):

    sub = sample_df.copy()

    if len(sub) < 20:
        print("Too few cells, skipping.")
        continue

    coords = np.column_stack([

        sub["global_x"].values,
        sub["global_y"].values

    ])

    theta = sub[
        "direction_rad"
    ].values

    # =====================================================
    # DETECT CLUSTERS
    # =====================================================

    sub["polar_cluster"] = detect_clusters(
        coords,
        theta
    )

    # =====================================================
    # SUMMARIZE
    # =====================================================

    polar_summary = summarize_clusters(
        sub,
        "polar_cluster"
    )

    polar_summary = polar_summary[
        polar_summary["significant"]
    ].copy()

    if polar_summary.empty:

        print("No valid clusters.")
        continue

    print(
        f"Significant clusters: "
        f"{len(polar_summary)}"
    )

    # =====================================================
    # CREATE UNIQUE CLUSTER IDS
    # =====================================================

    sub["migration_cluster"] = "-1"

    for _, row in polar_summary.iterrows():

        cid = row["cluster_id"]

        cluster_name = (
            f"{sample}_cluster_{cid}"
        )

        mask = (
            sub["polar_cluster"] == cid
        )

        sub.loc[
            mask,
            "migration_cluster"
        ] = cluster_name

        sub.loc[
            mask,
            "cluster_direction_rad"
        ] = row["direction_rad"]

        sub.loc[
            mask,
            "cluster_direction_deg"
        ] = row["direction_deg"]

        sub.loc[
            mask,
            "cluster_strength"
        ] = row["strength"]

        sub.loc[
            mask,
            "cluster_p_value"
        ] = row["p_value"]

        sub.loc[
            mask,
            "cluster_n_cells"
        ] = row["n_cells"]

    # =====================================================
    # SAVE BACK TO ORIGINAL ADATA
    # =====================================================

    cols_to_save = [

        "polar_cluster",

        "migration_cluster",

        "cluster_direction_rad",

        "cluster_direction_deg",

        "cluster_strength",

        "cluster_p_value",

        "cluster_n_cells"

    ]

    for col in cols_to_save:

        adata.obs.loc[
            sub.index,
            col
        ] = sub[col]

    # =====================================================
    # VISUALIZATION
    # =====================================================

    TOP_N_CLUSTERS = 50

    plot_summary = (
        polar_summary
        .sort_values(
            "n_cells",
            ascending=False
        )
        .head(TOP_N_CLUSTERS)
    )

    print(
        f"Plotting top {len(plot_summary)} clusters"
    )

    plt.figure(
        figsize=(10, 10)
    )

    # Background tumor cells
    plt.scatter(

        sample_df["global_x"],
        sample_df["global_y"],

        s=2,
        c="lightgray",
        alpha=0.5
    )

    colors = plt.cm.gist_rainbow(
        np.linspace(
            0,
            1,
            len(plot_summary)
        )
    )

    x_range = (
        sample_df["global_x"].max()
        -
        sample_df["global_x"].min()
    )

    arrow_length = 0.05 * x_range

    for color, (_, row) in zip(
        colors,
        plot_summary.iterrows()
    ):

        cid = row["cluster_id"]

        cluster_name = (
            f"{sample}_cluster_{cid}"
        )

        cluster_cells = sub[
            sub["migration_cluster"]
            == cluster_name
        ]

        plt.scatter(

            cluster_cells["global_x"],
            cluster_cells["global_y"],

            s=8,
            color=color,
            alpha=0.8,
            rasterized=True
        )

        cx = row["mean_x"]
        cy = row["mean_y"]

        theta = row["direction_rad"]

        dx = arrow_length * np.cos(theta)
        dy = arrow_length * np.sin(theta)

        plt.arrow(

            cx,
            cy,

            dx,
            dy,

            width=0.003 * x_range,
            head_width=0.01 * x_range,

            color=color,
            alpha=0.9
        )


    plt.gca().invert_yaxis()

    plt.gca().set_aspect(
        "equal"
    )

    plt.title(
        sample
    )


    plt.tight_layout()

    plt.savefig(

        os.path.join(
            OUTPUT_DIR,
            f"{sample}_migration_clusters.png"
        ),

        dpi=300
    )

    plt.close()

# =========================================================
# SAVE H5AD
# =========================================================

print("\nSaving new h5ad...")

adata.write(
    OUTPUT_H5AD
)

print(f"\nDone: {OUTPUT_H5AD}")
