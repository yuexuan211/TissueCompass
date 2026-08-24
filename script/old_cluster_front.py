##############################################################################
# IMPORTS
##############################################################################
import os
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib.pyplot as plt
from scipy.stats import ranksums
from statsmodels.stats.multitest import multipletests

##############################################################################
# INPUT
##############################################################################
INPUT = "front_microenvironment/front_environment_celltype.csv"

OUTPUT_DIR = "front_microenvironment/clustering_nobt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

##############################################################################
# LOAD TABLE
##############################################################################

df = pd.read_csv(INPUT)
TUMOR_THRESHOLD = 0.85

tumor_mask = df["Tumor"] > TUMOR_THRESHOLD

df_tumor = df.loc[tumor_mask].copy()
df_cluster = df.loc[~tumor_mask].copy()
##############################################################################
# METADATA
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
# GROUPED CELL-TYPE FEATURES
##############################################################################

feature_cols = [
    "CAF",
    "Vascular",
    "Macrophage",
    "T"
]

##############################################################################
# KEEP RAW PROPORTIONS
##############################################################################

raw_feature_df = df_cluster[feature_cols].copy()

non_tumor_sum = raw_feature_df.sum(axis=1)

keep = non_tumor_sum > 0

print(f"Removing {(~keep).sum()} environments with zero non-tumor cells.")

df_zero = df_cluster.loc[~keep].copy()

df_cluster = df_cluster.loc[keep].reset_index(drop=True)
raw_feature_df = raw_feature_df.loc[keep].reset_index(drop=True)
raw_feature_df = raw_feature_df.div(
    raw_feature_df.sum(axis=1),
    axis=0,
)

##############################################################################
# CLR TRANSFORMATION
##############################################################################

X = raw_feature_df.to_numpy(dtype=float)

eps = 1e-6

X = X + eps

logX = np.log(X)

clr = logX - logX.mean(axis=1, keepdims=True)

##############################################################################
# BUILD ANNDATA
##############################################################################

adata = ad.AnnData(clr)

adata.obs = df_cluster[metadata_cols].copy().reset_index(drop=True)

adata.var_names = feature_cols

##############################################################################
# SAVE RAW PROPORTIONS
##############################################################################
adata.layers["raw_proportion"] = raw_feature_df.to_numpy(dtype=np.float32)
##############################################################################
# SCALE CLR MATRIX
##############################################################################
adata.layers["clr"] = adata.X.copy()
sc.pp.scale(
    adata,
    zero_center=True,
    max_value=10,
)
##############################################################################
# PCA
##############################################################################

sc.tl.pca(
    adata,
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

##############################################################################
# NEIGHBOR GRAPH
##############################################################################

sc.pp.neighbors(
    adata,
    n_neighbors=10,
    n_pcs=min(5, adata.obsm["X_pca"].shape[1]),
)

##############################################################################
# UMAP
##############################################################################

sc.tl.umap(
    adata,
    min_dist=0.3,
    spread=1.0,
)

##############################################################################
# LEIDEN CLUSTERING
##############################################################################

sc.tl.leiden(
    adata,
    resolution=0.1,
    key_added="microenvironment_cluster",
)

df_cluster["microenvironment_cluster"] = adata.obs["microenvironment_cluster"].values

df_tumor["microenvironment_cluster"] = "Tumor"
final_df = pd.concat(
    [df_cluster, df_tumor],
    ignore_index=True,
)

final_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "front_environment_clusters_all.csv",
    ),
    index=False,
)

##############################################################################
# EXPORT METADATA
##############################################################################

adata.obs.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "front_environment_clusters.csv",
    ),
    index=False,
)

##############################################################################
# CLUSTER SIZE
##############################################################################

cluster_size = final_df["microenvironment_cluster"].value_counts().sort_index()

cluster_size.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "cluster_size.csv",
    )
)

##############################################################################
# SAMPLE × CLUSTER
##############################################################################

sc.pl.umap(
    adata,
    color=[
        "dataset",
        "microenvironment_cluster",
    ],
    frameon=False,
    size=70,
    wspace=0.45,
    show=False,
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "umap_sample_cluster.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.close()

##############################################################################
# SAMPLE × CLUSTER TABLE
##############################################################################

sample_cluster = pd.crosstab(
    final_df["dataset"],
    final_df["microenvironment_cluster"],
)

sample_cluster.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "sample_cluster_counts.csv",
    )
)

sample_cluster_fraction = pd.crosstab(
    final_df["dataset"],
    final_df["microenvironment_cluster"],
    normalize="index",
)

sample_cluster_fraction.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "sample_cluster_fraction.csv",
    )
)

##############################################################################
# RAW FEATURE MATRIX
##############################################################################

feature_df = pd.DataFrame(
    adata.layers["raw_proportion"],
    columns=adata.var_names,
    index=adata.obs_names,
)

##############################################################################
# OUTPUT DIRECTORY
##############################################################################

MARKER_DIR = os.path.join(
    OUTPUT_DIR,
    "marker_cellgroups",
)

os.makedirs(
    MARKER_DIR,
    exist_ok=True,
)

##############################################################################
# LEIDEN CLUSTERS
##############################################################################

clusters = sorted(
    adata.obs["microenvironment_cluster"].unique(),
    key=int,
)

##############################################################################
# DIFFERENTIAL CELL GROUP ANALYSIS
##############################################################################

all_results = []

for cluster in clusters:

    print("=" * 80)
    print(f"Cluster {cluster}")

    in_cluster = (adata.obs["microenvironment_cluster"] == cluster).values

    cluster_results = []

    ##########################################################################
    # Test every grouped cell type
    ##########################################################################

    for feature in adata.var_names:

        x = feature_df.loc[
            in_cluster,
            feature,
        ]

        y = feature_df.loc[
            ~in_cluster,
            feature,
        ]

        ######################################################################
        # Wilcoxon rank-sum
        ######################################################################

        statistic, pvalue = ranksums(
            x,
            y,
        )

        ######################################################################
        # Mean proportions
        ######################################################################

        mean_cluster = x.mean()

        mean_other = y.mean()

        difference = mean_cluster - mean_other

        cluster_results.append(
            [
                feature,
                mean_cluster,
                mean_other,
                difference,
                statistic,
                pvalue,
            ]
        )

    ##########################################################################
    # BUILD TABLE
    ##########################################################################

    cluster_results = pd.DataFrame(
        cluster_results,
        columns=[
            "cell_group",
            "cluster_mean",
            "other_mean",
            "difference",
            "statistic",
            "pvalue",
        ],
    )

    ##########################################################################
    # FDR
    ##########################################################################

    cluster_results["FDR"] = multipletests(
        cluster_results["pvalue"],
        method="fdr_bh",
    )[1]

    ##########################################################################
    # SORT
    ##########################################################################

    cluster_results = cluster_results.sort_values(
        [
            "FDR",
            "difference",
        ],
        ascending=[
            True,
            False,
        ],
    )

    ##########################################################################
    # ADD CLUSTER
    ##########################################################################

    cluster_results["cluster"] = cluster

    ##########################################################################
    # SAVE
    ##########################################################################

    cluster_results.to_csv(
        os.path.join(
            MARKER_DIR,
            f"cluster_{cluster}_markers.csv",
        ),
        index=False,
    )

    all_results.append(cluster_results)

##############################################################################
# COMBINE ALL CLUSTERS
##############################################################################

all_results = pd.concat(
    all_results,
    ignore_index=True,
)

all_results.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "all_cluster_markers.csv",
    ),
    index=False,
)

##############################################################################
# TOP MARKERS
##############################################################################

top_markers = (
    all_results.query("FDR < 0.05 and difference > 0").groupby("cluster").head(5)
)

top_markers.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "top_markers.csv",
    ),
    index=False,
)
