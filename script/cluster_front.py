#!/usr/bin/env python3

##############################################################################
# IMPORTS
##############################################################################

import os
import warnings

import numpy as np
import pandas as pd

import scanpy as sc
import anndata as ad

import matplotlib.pyplot as plt

from scipy.cluster.hierarchy import (
    linkage,
    fcluster,
    dendrogram,
)

from scipy.stats import ranksums

from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
)

from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")


##############################################################################
# CONFIG
##############################################################################

INPUT = "front_microenvironment/front_environment_celltype.csv"

OUTPUT_DIR = "front_microenvironment/invasive_front_discovery"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)

##############################################################################
# BIOLOGICAL PARAMETERS
##############################################################################

# Environments with Tumor > this value are considered tumor-dominant
# and are excluded from the non-tumor composition clustering.
TUMOR_THRESHOLD = 0.85

# Features used for UNSUPERVISED DISCOVERY
#
# These are the four major non-tumor populations.
FEATURE_COLS = [
    "CAF",
    "Vascular",
    "Macrophage",
    "T",
]

# Candidate numbers of states
K_RANGE = range(2, 7)

# Bootstrap parameters
N_BOOTSTRAP = 100
BOOTSTRAP_FRACTION = 0.80
RANDOM_SEED = 12345

# Small pseudocount for CLR
EPS = 1e-6

##############################################################################
# FINAL K
##############################################################################
#
# IMPORTANT:
# Do not blindly trust this value.
#
# Start with None:
#   -> script reports silhouette + stability for K=2...6
#
# Then, after inspection, you can set:
#
# FINAL_K = 3
#
# if K=3 gives the most biologically coherent/stable solution.
#
FINAL_K = None


##############################################################################
# LOAD DATA
##############################################################################

df = pd.read_csv(INPUT)

required_cols = [
    "environment_id",
    "dataset",
    "origin_x",
    "origin_y",
    "Tumor",
] + FEATURE_COLS

missing = [c for c in required_cols if c not in df.columns]

if len(missing) > 0:
    raise ValueError("Missing required columns:\n" + "\n".join(missing))


##############################################################################
# SELECT NON-TUMOR ENVIRONMENTS
##############################################################################

tumor_mask = df["Tumor"] > TUMOR_THRESHOLD

df_tumor = df.loc[tumor_mask].copy()

df_cluster = df.loc[~tumor_mask].copy()

##############################################################################
# REMOVE ENVIRONMENTS WITH ZERO NON-TUMOR COMPONENTS
##############################################################################

raw_feature_df = df_cluster[FEATURE_COLS].copy()

non_tumor_sum = raw_feature_df.sum(axis=1)

keep = non_tumor_sum > 0

n_removed = (~keep).sum()

df_zero = df_cluster.loc[~keep].copy()

df_cluster = df_cluster.loc[keep].reset_index(drop=True)

raw_feature_df = raw_feature_df.loc[keep].reset_index(drop=True)

##############################################################################
# RENORMALIZE NON-TUMOR COMPOSITION
##############################################################################

raw_feature_df = raw_feature_df.div(
    raw_feature_df.sum(axis=1),
    axis=0,
)


X = raw_feature_df.to_numpy(dtype=float)

X = X + EPS

logX = np.log(X)

clr = logX - logX.mean(axis=1, keepdims=True)


##############################################################################
# SCALE FEATURES
##############################################################################
clr_scaled = (clr - clr.mean(axis=0)) / clr.std(axis=0)

##############################################################################
# BUILD ANNDATA
##############################################################################

adata = ad.AnnData(X=clr_scaled.astype(np.float32))

adata.obs = df_cluster.copy().reset_index(drop=True)

adata.var_names = FEATURE_COLS

adata.layers["raw_proportion"] = raw_feature_df.to_numpy(dtype=np.float32)

adata.layers["clr"] = clr.astype(np.float32)


##############################################################################
# PCA
##############################################################################

n_pcs = min(
    len(FEATURE_COLS) - 1,
    len(adata) - 1,
)

sc.tl.pca(
    adata,
    n_comps=n_pcs,
    svd_solver="arpack",
)


##############################################################################
# PCA VARIANCE
##############################################################################

sc.pl.pca_variance_ratio(
    adata,
    log=True,
    show=False,
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "pca_variance.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# HIERARCHICAL CLUSTERING
##############################################################################

Z = linkage(
    clr_scaled,
    method="ward",
)


##############################################################################
# DENDROGRAM
##############################################################################

plt.figure(figsize=(14, 7))

dendrogram(
    Z,
    no_labels=True,
    color_threshold=None,
)

plt.xlabel("Invasive-front environments")

plt.ylabel("Ward distance")

plt.title("Hierarchical clustering of tumor invasive fronts")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "hierarchical_dendrogram.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# FUNCTION: GET CLUSTER LABELS
##############################################################################

def get_labels(
    linkage_matrix,
    k,
):

    return fcluster(
        linkage_matrix,
        t=k,
        criterion="maxclust",
    )


##############################################################################
# FUNCTION: BOOTSTRAP STABILITY
##############################################################################
def bootstrap_stability(
    X,
    full_labels,
    k,
    n_bootstrap=100,
    fraction=0.8,
    seed=12345,
):

    rng = np.random.default_rng(seed)

    n = X.shape[0]

    sample_size = int(n * fraction)

    scores = []

    for i in range(n_bootstrap):

        indices = rng.choice(
            n,
            size=sample_size,
            replace=False,
        )

        X_sub = X[indices]

        full_sub_labels = full_labels[indices]

        Z_sub = linkage(
            X_sub,
            method="ward",
        )

        sub_labels = get_labels(
            Z_sub,
            k,
        )

        ari = adjusted_rand_score(
            full_sub_labels,
            sub_labels,
        )

        scores.append(ari)

    return np.array(scores)


##############################################################################
# EVALUATE K
##############################################################################

evaluation_results = []

for k in K_RANGE:

    labels = get_labels(
        Z,
        k,
    )

    # Convert to zero-based labels only for internal calculations
    labels_zero = labels - 1

    # Silhouette
    silhouette = silhouette_score(
        clr_scaled,
        labels_zero,
        metric="euclidean",
    )

    # Cluster sizes
    counts = pd.Series(labels).value_counts()

    smallest_cluster = counts.min()

    largest_cluster = counts.max()

    # Bootstrap stability
    stability = bootstrap_stability(
        clr_scaled,
        labels,
        k,
        n_bootstrap=N_BOOTSTRAP,
        fraction=BOOTSTRAP_FRACTION,
        seed=RANDOM_SEED + k,
    )

    mean_ari = stability.mean()

    median_ari = np.median(stability)

    sd_ari = stability.std()

    evaluation_results.append(
        [
            k,
            silhouette,
            mean_ari,
            median_ari,
            sd_ari,
            smallest_cluster,
            largest_cluster,
        ]
    )

##############################################################################
# SAVE K EVALUATION
##############################################################################

evaluation_df = pd.DataFrame(
    evaluation_results,
    columns=[
        "K",
        "silhouette",
        "bootstrap_mean_ARI",
        "bootstrap_median_ARI",
        "bootstrap_sd_ARI",
        "smallest_cluster_size",
        "largest_cluster_size",
    ],
)

evaluation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "cluster_number_evaluation.csv",
    ),
    index=False,
)

##############################################################################
# PLOT K EVALUATION
##############################################################################

fig, ax1 = plt.subplots(figsize=(8, 5))

ax1.plot(
    evaluation_df["K"],
    evaluation_df["silhouette"],
    marker="o",
)

ax1.set_xlabel("Number of states (K)")

ax1.set_ylabel("Silhouette score")

ax1.set_xticks(list(K_RANGE))

ax2 = ax1.twinx()

ax2.plot(
    evaluation_df["K"],
    evaluation_df["bootstrap_mean_ARI"],
    marker="s",
)

ax2.set_ylabel("Bootstrap mean ARI")

plt.title("Evaluation of invasive-front state number")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "cluster_number_evaluation.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# SELECT FINAL K
##############################################################################

if FINAL_K is None:

    print()
    print("=" * 80)
    print("NO FINAL_K SPECIFIED")
    print("=" * 80)

    print("The script will use K=3 as a provisional discovery solution.")

    print(
        "Please inspect cluster_number_evaluation.csv "
        "and consider K=2-4 based on stability and biology."
    )

    FINAL_K = 3


##############################################################################
# FINAL CLUSTERING
##############################################################################

print()
print("=" * 80)
print(f"FINAL DISCOVERY CLUSTERING: K = {FINAL_K}")
print("=" * 80)

final_labels = get_labels(
    Z,
    FINAL_K,
)

# Make labels easier to read
final_labels = np.array([f"State_{x}" for x in final_labels])

adata.obs["invasive_front_state"] = final_labels


df_cluster["invasive_front_state"] = final_labels


##############################################################################
# CLUSTER SIZE
##############################################################################

cluster_size = df_cluster["invasive_front_state"].value_counts().sort_index()

cluster_size.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "invasive_front_state_size.csv",
    )
)


##############################################################################
# STATE COMPOSITION
##############################################################################

state_composition = df_cluster.groupby("invasive_front_state")[FEATURE_COLS].mean()

state_composition.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "state_mean_composition.csv",
    )
)

print()
print("=" * 80)
print("STATE COMPOSITION")
print("=" * 80)

print(state_composition)


##############################################################################
# STATE COMPOSITION HEATMAP
##############################################################################

plt.figure(figsize=(8, 5))

plt.imshow(
    state_composition.values,
    aspect="auto",
)

plt.xticks(
    range(len(FEATURE_COLS)),
    FEATURE_COLS,
)

plt.yticks(
    range(len(state_composition)),
    state_composition.index,
)

plt.colorbar(label="Mean proportion")

plt.xlabel("Cell group")

plt.ylabel("Invasive-front state")

plt.title("Cellular composition of invasive-front states")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "state_composition_heatmap.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# PCA PLOT
##############################################################################

sc.pl.pca(
    adata,
    color="invasive_front_state",
    frameon=False,
    show=False,
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "pca_invasive_front_states.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# UMAP
##############################################################################
#
# UMAP is visualization only.
#
# It is NOT used to define the states.
##############################################################################

sc.pp.neighbors(
    adata,
    n_neighbors=min(
        15,
        len(adata) - 1,
    ),
    n_pcs=min(
        3,
        adata.obsm["X_pca"].shape[1],
    ),
)

sc.tl.umap(
    adata,
    min_dist=0.3,
    spread=1.0,
)

sc.pl.umap(
    adata,
    color="invasive_front_state",
    frameon=False,
    size=60,
    show=False,
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "umap_invasive_front_states.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()


##############################################################################
# DATASET × STATE
##############################################################################

sample_state = pd.crosstab(
    df_cluster["dataset"],
    df_cluster["invasive_front_state"],
)

sample_state.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "dataset_state_counts.csv",
    )
)


sample_state_fraction = pd.crosstab(
    df_cluster["dataset"],
    df_cluster["invasive_front_state"],
    normalize="index",
)

sample_state_fraction.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "dataset_state_fraction.csv",
    )
)


##############################################################################
# ADD TUMOR ENVIRONMENTS
##############################################################################

df_tumor["invasive_front_state"] = "Tumor"

final_df = pd.concat(
    [
        df_cluster,
        df_tumor,
    ],
    ignore_index=True,
)


##############################################################################
# SAVE ALL ENVIRONMENTS
##############################################################################

final_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "front_environment_states_all.csv",
    ),
    index=False,
)


##############################################################################
# SAVE NON-TUMOR ENVIRONMENTS
##############################################################################

df_cluster.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "front_environment_states.csv",
    ),
    index=False,
)


##############################################################################
# SAVE ZERO NON-TUMOR ENVIRONMENTS
##############################################################################

if len(df_zero) > 0:

    df_zero.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "excluded_zero_non_tumor.csv",
        ),
        index=False,
    )


##############################################################################
# DIFFERENTIAL CELL-GROUP ANALYSIS
##############################################################################
#
# IMPORTANT:
#
# This is CHARACTERIZATION of discovered states.
# It is NOT used for clustering.
##############################################################################

print()
print("=" * 80)
print("STATE CHARACTERIZATION")
print("=" * 80)

feature_df = pd.DataFrame(
    adata.layers["raw_proportion"],
    columns=FEATURE_COLS,
)


all_results = []

states = sorted(adata.obs["invasive_front_state"].unique())

for state in states:

    print()
    print(f"State: {state}")

    in_state = adata.obs["invasive_front_state"].values == state

    state_results = []

    for feature in FEATURE_COLS:

        x = feature_df.loc[
            in_state,
            feature,
        ]

        y = feature_df.loc[
            ~in_state,
            feature,
        ]

        statistic, pvalue = ranksums(
            x,
            y,
        )

        mean_state = x.mean()

        mean_other = y.mean()

        difference = mean_state - mean_other

        state_results.append(
            [
                feature,
                mean_state,
                mean_other,
                difference,
                statistic,
                pvalue,
            ]
        )

    state_results = pd.DataFrame(
        state_results,
        columns=[
            "cell_group",
            "state_mean",
            "other_mean",
            "difference",
            "statistic",
            "pvalue",
        ],
    )

    state_results["FDR"] = multipletests(
        state_results["pvalue"],
        method="fdr_bh",
    )[1]

    state_results = state_results.sort_values(
        [
            "FDR",
            "difference",
        ],
        ascending=[
            True,
            False,
        ],
    )

    state_results["state"] = state

    all_results.append(state_results)


##############################################################################
# COMBINE CHARACTERIZATION RESULTS
##############################################################################

all_results = pd.concat(
    all_results,
    ignore_index=True,
)

all_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "state_cellgroup_characterization.csv",
    ),
    index=False,
)


##############################################################################
# VASCULAR PRESENCE / ABSENCE
##############################################################################
#
# THIS IS AN EXTERNAL CHARACTERIZATION.
#
# It was NOT used to define the states.
##############################################################################

print()
print("=" * 80)
print("VASCULAR PRESENCE / ABSENCE")
print("=" * 80)

df_cluster["vascular_status"] = np.where(
    df_cluster["Vascular"] > 0,
    "Vascular_present",
    "Vascular_absent",
)


##############################################################################
# VASCULAR STATUS BY STATE
##############################################################################

vascular_state_counts = pd.crosstab(
    df_cluster["invasive_front_state"],
    df_cluster["vascular_status"],
)

vascular_state_counts.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "state_vascular_status_counts.csv",
    )
)


vascular_state_fraction = pd.crosstab(
    df_cluster["invasive_front_state"],
    df_cluster["vascular_status"],
    normalize="index",
)

vascular_state_fraction.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "state_vascular_status_fraction.csv",
    )
)


##############################################################################
# VASCULAR ZERO VS NON-ZERO COMPARISON
##############################################################################
#
# This is a separate biological analysis.
##############################################################################

vascular_results = []

for feature in [
    "CAF",
    "Macrophage",
    "T",
]:

    x = df_cluster.loc[
        df_cluster["vascular_status"] == "Vascular_present",
        feature,
    ]

    y = df_cluster.loc[
        df_cluster["vascular_status"] == "Vascular_absent",
        feature,
    ]

    if len(x) > 0 and len(y) > 0:

        statistic, pvalue = ranksums(
            x,
            y,
        )

        vascular_results.append(
            [
                feature,
                len(x),
                len(y),
                x.mean(),
                y.mean(),
                x.mean() - y.mean(),
                statistic,
                pvalue,
            ]
        )


vascular_results = pd.DataFrame(
    vascular_results,
    columns=[
        "cell_group",
        "n_vascular_present",
        "n_vascular_absent",
        "vascular_present_mean",
        "vascular_absent_mean",
        "difference",
        "statistic",
        "pvalue",
    ],
)


if len(vascular_results) > 0:

    vascular_results["FDR"] = multipletests(
        vascular_results["pvalue"],
        method="fdr_bh",
    )[1]


vascular_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "vascular_presence_characterization.csv",
    ),
    index=False,
)


##############################################################################
# STATE × VASCULAR COMPOSITION
##############################################################################

state_vascular = df_cluster.groupby("invasive_front_state")[FEATURE_COLS].mean()

state_vascular.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "state_vascular_composition.csv",
    )
)


##############################################################################
# SAVE ADATA
##############################################################################

adata.write(
    os.path.join(
        OUTPUT_DIR,
        "invasive_front_states.h5ad",
    )
)

