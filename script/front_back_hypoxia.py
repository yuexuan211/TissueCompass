#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import sparse
from scipy.stats import kruskal, mannwhitneyu

# ============================================================
# INPUT / OUTPUT
# ============================================================

H5AD = "front_microenvironment/xenium_with_microenvironment.h5ad"

FRONT_PARQUET = "front_environment_cells.parquet"

BACK_PARQUET = "back_environment_cells.parquet"

HALLMARK_GMT = "../fig4/human_gene_sets/hallmark.gmt"

OUTDIR = "hypoxia_analysis"

os.makedirs(OUTDIR, exist_ok=True)


# ============================================================
# COLUMN DEFINITIONS
# ============================================================

DATASET_COL = "dataset"

MICROENV_COL = "microenvironment_cluster"

MIGRATION_COL = "migration_cluster"

CELL_UID_COL = "cell_uid"

ENV_MIGRATION_COL = "environment_migration_cluster"

ENV_MICROENV_COL = "environment_microenvironment_cluster"


# ============================================================
# HELPER FUNCTIONS
# ============================================================


def bh_fdr(pvalues):
    """
    Benjamini-Hochberg FDR correction.
    """

    pvalues = np.asarray(pvalues, dtype=float)

    adjusted = np.full(
        len(pvalues),
        np.nan,
    )

    valid = np.isfinite(pvalues)

    if valid.sum() == 0:
        return adjusted

    pv = pvalues[valid]

    order = np.argsort(pv)

    ranked = pv[order]

    n = len(ranked)

    adj = ranked * n / np.arange(1, n + 1)

    adj = np.minimum.accumulate(adj[::-1])[::-1]

    adj = np.minimum(
        adj,
        1.0,
    )

    result = np.empty_like(adj)

    result[order] = adj

    adjusted[valid] = result

    return adjusted


def summarize_population(
    df,
    population_name,
):
    """
    Summarize hypoxia score by dataset × microenvironment.
    """

    result = (
        df.groupby(
            [
                DATASET_COL,
                MICROENV_COL,
            ]
        )["hypoxia_score"]
        .agg(
            n="count",
            mean="mean",
            median="median",
            std="std",
            min="min",
            max="max",
        )
        .reset_index()
    )

    result["population"] = population_name

    return result


def save_heatmap(
    table,
    value_col,
    output_file,
    title,
    center=None,
):
    """
    Save dataset × microenvironment heatmap.
    """

    if table.empty:
        return

    heatmap = table.pivot(
        index=DATASET_COL,
        columns=MICROENV_COL,
        values=value_col,
    )

    if heatmap.empty:
        return

    plt.figure(
        figsize=(
            max(
                8,
                heatmap.shape[1] * 0.7,
            ),
            max(
                5,
                heatmap.shape[0] * 0.5,
            ),
        )
    )

    sns.heatmap(
        heatmap,
        cmap="RdBu_r",
        center=center,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
    )

    plt.xlabel("Microenvironment cluster")

    plt.ylabel("Dataset")

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


def save_violin(
    df,
    output_file,
    title,
):
    """
    Save dataset × microenvironment violin plot.
    """

    if df.empty:
        return

    g = sns.catplot(
        data=df,
        x=MICROENV_COL,
        y="hypoxia_score",
        hue=DATASET_COL,
        kind="violin",
        inner="box",
        cut=0,
        height=5,
        aspect=1.4,
    )

    g.set_axis_labels(
        "Microenvironment cluster",
        "Hallmark Hypoxia score",
    )

    g.figure.suptitle(
        title,
        y=1.03,
    )

    g.figure.tight_layout()

    g.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 1. READ HALLMARK HYPOXIA GENE SET
# ============================================================
hypoxia_genes = set()

with open(
    HALLMARK_GMT,
    "r",
) as f:

    for line in f:

        fields = line.strip().split("\t")

        if len(fields) < 3:
            continue

        if fields[0] == "HALLMARK_HYPOXIA":

            hypoxia_genes = set(fields[2:])

            break


if len(hypoxia_genes) == 0:

    raise ValueError("HALLMARK_HYPOXIA was not found in:\n" f"{HALLMARK_GMT}")


hypoxia_genes = {str(g).upper() for g in hypoxia_genes}

# ============================================================
# 2. LOAD H5AD
# ============================================================
adata = sc.read_h5ad(H5AD)

front_df = pd.read_parquet(FRONT_PARQUET)

back_df = pd.read_parquet(BACK_PARQUET)

# ============================================================
# 5. CHECK H5AD METADATA
# ============================================================

required_h5ad_cols = [
    DATASET_COL,
    MICROENV_COL,
    MIGRATION_COL,
]

for col in required_h5ad_cols:

    if col not in adata.obs.columns:

        raise ValueError(f"'{col}' column not found " "in adata.obs")

required_environment_cols = [
    CELL_UID_COL,
    ENV_MIGRATION_COL,
    ENV_MICROENV_COL,
]

for col in required_environment_cols:

    if col not in front_df.columns:

        raise ValueError(f"'{col}' column not found " "in front parquet")

for col in required_environment_cols:

    if col not in back_df.columns:

        raise ValueError(f"'{col}' column not found " "in back parquet")

# ============================================================
# 8. NORMALIZE TYPES
# ============================================================
adata.var_names = adata.var_names.astype(str)
adata.obs[DATASET_COL] = adata.obs[DATASET_COL].astype(str)
adata.obs[MICROENV_COL] = adata.obs[MICROENV_COL].astype(str)
adata.obs[MIGRATION_COL] = adata.obs[MIGRATION_COL].astype(str)

front_df[CELL_UID_COL] = front_df[CELL_UID_COL].astype(str)
front_df[ENV_MIGRATION_COL] = front_df[ENV_MIGRATION_COL].astype(str)
front_df[ENV_MICROENV_COL] = front_df[ENV_MICROENV_COL].astype(str)

back_df[CELL_UID_COL] = back_df[CELL_UID_COL].astype(str)
back_df[ENV_MIGRATION_COL] = back_df[ENV_MIGRATION_COL].astype(str)
back_df[ENV_MICROENV_COL] = back_df[ENV_MICROENV_COL].astype(str)

# ============================================================
# 9. MATCH HALLMARK HYPOXIA GENES
# ============================================================

gene_lookup = {gene.upper(): gene for gene in adata.var_names}
genes_present = []
for gene in sorted(hypoxia_genes):
    if gene in gene_lookup:
        genes_present.append(gene_lookup[gene])


genes_missing = sorted(hypoxia_genes - {g.upper() for g in genes_present})
if len(genes_present) < 3:
    raise ValueError("Too few Hallmark Hypoxia genes " "were detected in the dataset.")


pd.DataFrame({"gene": genes_present}).to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_genes_present.csv",
    ),
    index=False,
)


pd.DataFrame({"gene": genes_missing}).to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_genes_missing.csv",
    ),
    index=False,
)


# ============================================================
# 10. CALCULATE HYPOXIA SCORE
# ============================================================
sc.tl.score_genes(
    adata,
    gene_list=genes_present,
    score_name="hypoxia_score",
    use_raw=False,
)


# ============================================================
# 11. PREPARE H5AD METADATA
# ============================================================

h5ad_metadata = adata.obs[
    [
        DATASET_COL,
        MICROENV_COL,
        MIGRATION_COL,
    ]
].copy()

h5ad_metadata[CELL_UID_COL] = h5ad_metadata.index.astype(str)


# ============================================================
# 12. REMOVE DUPLICATE FRONT CELL IDS
# ============================================================

front_duplicate_mask = front_df[CELL_UID_COL].duplicated()
n_front_duplicates = front_duplicate_mask.sum()


if n_front_duplicates > 0:
    front_df = front_df.drop_duplicates(
        subset=[CELL_UID_COL],
        keep="first",
    ).copy()


# ============================================================
# 13. REMOVE DUPLICATE BACK CELL IDS
# ============================================================

back_duplicate_mask = back_df[CELL_UID_COL].duplicated()
n_back_duplicates = back_duplicate_mask.sum()

if n_back_duplicates > 0:
    back_df = back_df.drop_duplicates(
        subset=[CELL_UID_COL],
        keep="first",
    ).copy()


# ============================================================
# 14. MATCH FRONT CELLS
# ============================================================

front_match = h5ad_metadata.merge(
    front_df[
        [
            CELL_UID_COL,
            ENV_MIGRATION_COL,
            ENV_MICROENV_COL,
        ]
    ],
    on=CELL_UID_COL,
    how="left",
    indicator=True,
)


front_match["is_in_front_parquet"] = front_match["_merge"] == "both"
front_match["migration_cluster_match"] = False
front_mask = front_match["is_in_front_parquet"]
front_match.loc[
    front_mask,
    "migration_cluster_match",
] = (
    front_match.loc[
        front_mask,
        MIGRATION_COL,
    ]
    == front_match.loc[
        front_mask,
        ENV_MIGRATION_COL,
    ]
)


front_match["microenvironment_cluster_match"] = False
front_match.loc[
    front_mask,
    "microenvironment_cluster_match",
] = (
    front_match.loc[
        front_mask,
        MICROENV_COL,
    ]
    == front_match.loc[
        front_mask,
        ENV_MICROENV_COL,
    ]
)


front_match["is_invasive_front"] = (
    front_match["is_in_front_parquet"]
    & front_match["migration_cluster_match"]
    & front_match["microenvironment_cluster_match"]
)


# ============================================================
# 15. MATCH BACK CELLS
# ============================================================

back_match = h5ad_metadata.merge(
    back_df[
        [
            CELL_UID_COL,
            ENV_MIGRATION_COL,
            ENV_MICROENV_COL,
        ]
    ],
    on=CELL_UID_COL,
    how="left",
    indicator=True,
)


back_match["is_in_back_parquet"] = back_match["_merge"] == "both"
back_match["migration_cluster_match"] = False
back_mask = back_match["is_in_back_parquet"]
back_match.loc[
    back_mask,
    "migration_cluster_match",
] = (
    back_match.loc[
        back_mask,
        MIGRATION_COL,
    ]
    == back_match.loc[
        back_mask,
        ENV_MIGRATION_COL,
    ]
)


back_match["microenvironment_cluster_match"] = False
back_match.loc[
    back_mask,
    "microenvironment_cluster_match",
] = (
    back_match.loc[
        back_mask,
        MICROENV_COL,
    ]
    == back_match.loc[
        back_mask,
        ENV_MICROENV_COL,
    ]
)


back_match["is_back"] = (
    back_match["is_in_back_parquet"]
    & back_match["migration_cluster_match"]
    & back_match["microenvironment_cluster_match"]
)

# ============================================================
# 17. CHECK FRONT/BACK OVERLAP
# ============================================================

front_ids = set(
    front_match.loc[
        front_match["is_invasive_front"],
        CELL_UID_COL,
    ]
)

back_ids = set(
    back_match.loc[
        back_match["is_back"],
        CELL_UID_COL,
    ]
)

front_back_overlap = front_ids & back_ids

if len(front_back_overlap) > 0:
    pd.DataFrame({CELL_UID_COL: sorted(front_back_overlap)}).to_csv(
        os.path.join(
            OUTDIR,
            "front_back_overlapping_cells.csv",
        ),
        index=False,
    )


# ============================================================
# 18. SAVE MATCHING QC
# ============================================================

front_match.to_csv(
    os.path.join(
        OUTDIR,
        "front_cell_matching_qc.csv",
    ),
    index=False,
)

back_match.to_csv(
    os.path.join(
        OUTDIR,
        "back_cell_matching_qc.csv",
    ),
    index=False,
)


# ============================================================
# 19. SAVE MISMATCHES
# ============================================================

front_mismatch = front_match[
    front_match["is_in_front_parquet"]
    & (
        ~front_match["migration_cluster_match"]
        | ~front_match["microenvironment_cluster_match"]
    )
].copy()

front_mismatch.to_csv(
    os.path.join(
        OUTDIR,
        "front_cluster_mismatches.csv",
    ),
    index=False,
)


back_mismatch = back_match[
    back_match["is_in_back_parquet"]
    & (
        ~back_match["migration_cluster_match"]
        | ~back_match["microenvironment_cluster_match"]
    )
].copy()

back_mismatch.to_csv(
    os.path.join(
        OUTDIR,
        "back_cluster_mismatches.csv",
    ),
    index=False,
)


# ============================================================
# 20. TRANSFER FRONT/BACK STATUS TO ADATA
# ============================================================

front_status = (
    front_match.set_index(CELL_UID_COL)["is_invasive_front"]
    .reindex(adata.obs_names.astype(str))
    .fillna(False)
    .astype(bool)
)


back_status = (
    back_match.set_index(CELL_UID_COL)["is_back"]
    .reindex(adata.obs_names.astype(str))
    .fillna(False)
    .astype(bool)
)


adata.obs["is_invasive_front"] = front_status.values
adata.obs["is_back"] = back_status.values


# ============================================================
# 21. DEFINE POPULATIONS
# ============================================================

whole_cells = adata.obs.copy()
front_cells = adata.obs[adata.obs["is_invasive_front"]].copy()
back_cells = adata.obs[adata.obs["is_back"]].copy()

# ============================================================
# 22. SAVE PER-CELL SCORES
# ============================================================

cell_scores = adata.obs[
    [
        DATASET_COL,
        MICROENV_COL,
        MIGRATION_COL,
        "is_invasive_front",
        "is_back",
        "hypoxia_score",
    ]
].copy()

cell_scores[CELL_UID_COL] = cell_scores.index.astype(str)
cell_scores.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_score_per_cell.csv",
    ),
    index=False,
)


# ============================================================
# 23. WHOLE TUMOR SUMMARY
# ============================================================

summary_whole = summarize_population(
    whole_cells,
    "whole_tumor",
)
summary_whole.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_score_whole_tumor_by_dataset_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 24. FRONT SUMMARY
# ============================================================

summary_front = summarize_population(
    front_cells,
    "invasive_front",
)
summary_front.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_score_invasive_front_by_dataset_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 25. BACK SUMMARY
# ============================================================

summary_back = summarize_population(
    back_cells,
    "back",
)
summary_back.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_score_back_by_dataset_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 26. COMBINE THREE POPULATIONS
# ============================================================

population_summary = pd.concat(
    [
        summary_whole,
        summary_front,
        summary_back,
    ],
    ignore_index=True,
)

population_summary.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_score_all_populations_by_dataset_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 27. EXTRACT HYPOXIA GENE EXPRESSION
# ============================================================

X = adata[:, genes_present].X
if sparse.issparse(X):
    X = X.toarray()


gene_expression = pd.DataFrame(
    X,
    index=adata.obs_names,
    columns=genes_present,
)


gene_expression[DATASET_COL] = adata.obs[DATASET_COL].values
gene_expression[MICROENV_COL] = adata.obs[MICROENV_COL].values
gene_expression[MIGRATION_COL] = adata.obs[MIGRATION_COL].values
gene_expression["is_invasive_front"] = adata.obs["is_invasive_front"].values
gene_expression["is_back"] = adata.obs["is_back"].values

# ============================================================
# 28. WHOLE TUMOR GENE MEAN
# ============================================================

gene_mean_whole = gene_expression.groupby(
    [
        DATASET_COL,
        MICROENV_COL,
    ]
)[genes_present].mean()

gene_mean_whole.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_mean_whole_tumor_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 29. FRONT GENE MEAN
# ============================================================

gene_mean_front = (
    gene_expression[gene_expression["is_invasive_front"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .mean()
)

gene_mean_front.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_mean_invasive_front_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 30. BACK GENE MEAN
# ============================================================

gene_mean_back = (
    gene_expression[gene_expression["is_back"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .mean()
)

gene_mean_back.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_mean_back_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 31. WHOLE TUMOR GENE MEDIAN
# ============================================================

gene_median_whole = gene_expression.groupby(
    [
        DATASET_COL,
        MICROENV_COL,
    ]
)[genes_present].median()

gene_median_whole.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_median_whole_tumor_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 32. FRONT GENE MEDIAN
# ============================================================

gene_median_front = (
    gene_expression[gene_expression["is_invasive_front"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .median()
)

gene_median_front.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_median_invasive_front_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 33. BACK GENE MEDIAN
# ============================================================

gene_median_back = (
    gene_expression[gene_expression["is_back"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .median()
)

gene_median_back.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_median_back_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 34. WHOLE TUMOR GENE DETECTION
# ============================================================

gene_detection_whole = gene_expression.groupby(
    [
        DATASET_COL,
        MICROENV_COL,
    ]
)[
    genes_present
].apply(lambda x: (x > 0).mean())

gene_detection_whole.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_fraction_positive_whole_tumor_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 35. FRONT GENE DETECTION
# ============================================================

gene_detection_front = (
    gene_expression[gene_expression["is_invasive_front"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .apply(lambda x: (x > 0).mean())
)

gene_detection_front.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_fraction_positive_invasive_front_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 36. BACK GENE DETECTION
# ============================================================

gene_detection_back = (
    gene_expression[gene_expression["is_back"]]
    .groupby(
        [
            DATASET_COL,
            MICROENV_COL,
        ]
    )[genes_present]
    .apply(lambda x: (x > 0).mean())
)

gene_detection_back.to_csv(
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_gene_fraction_positive_back_by_dataset_microenvironment.csv",
    )
)


# ============================================================
# 37. WHOLE TUMOR KRUSKAL-WALLIS
# ============================================================

whole_microenv_stats = []


for microenv, microenv_df in whole_cells.groupby(MICROENV_COL):
    groups = []
    datasets_used = []
    for dataset, dataset_df in microenv_df.groupby(DATASET_COL):
        values = dataset_df["hypoxia_score"].dropna().values
        if len(values) > 1:
            groups.append(values)
            datasets_used.append(dataset)

    if len(groups) >= 2:
        H, p = kruskal(*groups)
        whole_microenv_stats.append(
            {
                MICROENV_COL: microenv,
                "n_datasets": len(groups),
                "datasets": ";".join(
                    map(
                        str,
                        datasets_used,
                    )
                ),
                "H": H,
                "p_value": p,
            }
        )


whole_microenv_stats = pd.DataFrame(whole_microenv_stats)
if len(whole_microenv_stats) > 0:
    whole_microenv_stats["p_adj"] = bh_fdr(whole_microenv_stats["p_value"].values)


whole_microenv_stats.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_statistics_whole_tumor_by_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 38. FRONT KRUSKAL-WALLIS
# ============================================================

front_microenv_stats = []


for microenv, microenv_df in front_cells.groupby(MICROENV_COL):
    groups = []
    datasets_used = []
    for dataset, dataset_df in microenv_df.groupby(DATASET_COL):
        values = dataset_df["hypoxia_score"].dropna().values

        if len(values) > 1:
            groups.append(values)
            datasets_used.append(dataset)

    if len(groups) >= 2:
        H, p = kruskal(*groups)
        front_microenv_stats.append(
            {
                MICROENV_COL: microenv,
                "n_datasets": len(groups),
                "datasets": ";".join(
                    map(
                        str,
                        datasets_used,
                    )
                ),
                "H": H,
                "p_value": p,
            }
        )


front_microenv_stats = pd.DataFrame(front_microenv_stats)


if len(front_microenv_stats) > 0:
    front_microenv_stats["p_adj"] = bh_fdr(front_microenv_stats["p_value"].values)


front_microenv_stats.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_statistics_invasive_front_by_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 39. BACK KRUSKAL-WALLIS
# ============================================================

back_microenv_stats = []


for microenv, microenv_df in back_cells.groupby(MICROENV_COL):
    groups = []
    datasets_used = []
    for dataset, dataset_df in microenv_df.groupby(DATASET_COL):
        values = dataset_df["hypoxia_score"].dropna().values
        if len(values) > 1:
            groups.append(values)
            datasets_used.append(dataset)

    if len(groups) >= 2:
        H, p = kruskal(*groups)
        back_microenv_stats.append(
            {
                MICROENV_COL: microenv,
                "n_datasets": len(groups),
                "datasets": ";".join(
                    map(
                        str,
                        datasets_used,
                    )
                ),
                "H": H,
                "p_value": p,
            }
        )


back_microenv_stats = pd.DataFrame(back_microenv_stats)
if len(back_microenv_stats) > 0:
    back_microenv_stats["p_adj"] = bh_fdr(back_microenv_stats["p_value"].values)


back_microenv_stats.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_statistics_back_by_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 40. WHOLE vs FRONT
# ============================================================

whole_front_results = []


all_groups = whole_cells[
    [
        DATASET_COL,
        MICROENV_COL,
    ]
].drop_duplicates()


for _, row in all_groups.iterrows():
    dataset = row[DATASET_COL]
    microenv = row[MICROENV_COL]
    whole_values = (
        whole_cells[
            (whole_cells[DATASET_COL] == dataset)
            & (whole_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )

    front_values = (
        front_cells[
            (front_cells[DATASET_COL] == dataset)
            & (front_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )

    if len(whole_values) >= 2 and len(front_values) >= 2:
        U, p = mannwhitneyu(
            whole_values,
            front_values,
            alternative="two-sided",
        )

    else:

        U = np.nan
        p = np.nan

    whole_front_results.append(
        {
            DATASET_COL: dataset,
            MICROENV_COL: microenv,
            "n_whole": len(whole_values),
            "n_front": len(front_values),
            "mean_whole": (np.mean(whole_values) if len(whole_values) else np.nan),
            "mean_front": (np.mean(front_values) if len(front_values) else np.nan),
            "median_whole": (np.median(whole_values) if len(whole_values) else np.nan),
            "median_front": (np.median(front_values) if len(front_values) else np.nan),
            "U": U,
            "p_value": p,
        }
    )


whole_front_results = pd.DataFrame(whole_front_results)
whole_front_results["p_adj"] = bh_fdr(whole_front_results["p_value"].values)
whole_front_results["mean_gap"] = (
    whole_front_results["mean_whole"] - whole_front_results["mean_front"]
)
whole_front_results["median_gap"] = (
    whole_front_results["median_whole"] - whole_front_results["median_front"]
)
whole_front_results["relative_mean_gap"] = whole_front_results[
    "mean_gap"
] / whole_front_results["mean_whole"].replace(
    0,
    np.nan,
)


whole_front_results.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_whole_vs_front_statistics.csv",
    ),
    index=False,
)


# ============================================================
# 41. WHOLE vs BACK
# ============================================================

whole_back_results = []


for _, row in all_groups.iterrows():
    dataset = row[DATASET_COL]
    microenv = row[MICROENV_COL]
    whole_values = (
        whole_cells[
            (whole_cells[DATASET_COL] == dataset)
            & (whole_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )

    back_values = (
        back_cells[
            (back_cells[DATASET_COL] == dataset)
            & (back_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )

    if len(whole_values) >= 2 and len(back_values) >= 2:

        U, p = mannwhitneyu(
            whole_values,
            back_values,
            alternative="two-sided",
        )

    else:

        U = np.nan
        p = np.nan

    whole_back_results.append(
        {
            DATASET_COL: dataset,
            MICROENV_COL: microenv,
            "n_whole": len(whole_values),
            "n_back": len(back_values),
            "mean_whole": (np.mean(whole_values) if len(whole_values) else np.nan),
            "mean_back": (np.mean(back_values) if len(back_values) else np.nan),
            "median_whole": (np.median(whole_values) if len(whole_values) else np.nan),
            "median_back": (np.median(back_values) if len(back_values) else np.nan),
            "U": U,
            "p_value": p,
        }
    )


whole_back_results = pd.DataFrame(whole_back_results)
whole_back_results["p_adj"] = bh_fdr(whole_back_results["p_value"].values)


whole_back_results["mean_gap"] = (
    whole_back_results["mean_whole"] - whole_back_results["mean_back"]
)


whole_back_results["median_gap"] = (
    whole_back_results["median_whole"] - whole_back_results["median_back"]
)


whole_back_results["relative_mean_gap"] = whole_back_results[
    "mean_gap"
] / whole_back_results["mean_whole"].replace(
    0,
    np.nan,
)


whole_back_results.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_whole_vs_back_statistics.csv",
    ),
    index=False,
)


front_back_results = []
all_front_back_groups = pd.concat(
    [
        front_cells[
            [
                DATASET_COL,
                MICROENV_COL,
            ]
        ],
        back_cells[
            [
                DATASET_COL,
                MICROENV_COL,
            ]
        ],
    ],
    ignore_index=True,
).drop_duplicates()


for _, row in all_front_back_groups.iterrows():
    dataset = row[DATASET_COL]
    microenv = row[MICROENV_COL]
    front_values = (
        front_cells[
            (front_cells[DATASET_COL] == dataset)
            & (front_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )

    back_values = (
        back_cells[
            (back_cells[DATASET_COL] == dataset)
            & (back_cells[MICROENV_COL] == microenv)
        ]["hypoxia_score"]
        .dropna()
        .values
    )


    if len(front_values) >= 2 and len(back_values) >= 2:

        U, p = mannwhitneyu(
            front_values,
            back_values,
            alternative="two-sided",
        )

    else:

        U = np.nan
        p = np.nan

    # --------------------------------------------------------
    # Summary statistics
    # --------------------------------------------------------

    mean_front = np.mean(front_values) if len(front_values) > 0 else np.nan

    mean_back = np.mean(back_values) if len(back_values) > 0 else np.nan

    median_front = np.median(front_values) if len(front_values) > 0 else np.nan

    median_back = np.median(back_values) if len(back_values) > 0 else np.nan

    front_back_results.append(
        {
            DATASET_COL: dataset,
            MICROENV_COL: microenv,
            "n_front": len(front_values),
            "n_back": len(back_values),
            "mean_front": mean_front,
            "mean_back": mean_back,
            "median_front": median_front,
            "median_back": median_back,
            # MAIN GAP:
            # positive = front more hypoxic
            "front_minus_back_mean": mean_front - mean_back,
            # positive = front more hypoxic
            "front_minus_back_median": median_front - median_back,
            "U": U,
            "p_value": p,
        }
    )


front_back_results = pd.DataFrame(front_back_results)


# ============================================================
# 43. FDR FOR FRONT vs BACK
# ============================================================

if len(front_back_results) > 0:

    front_back_results["p_adj"] = bh_fdr(front_back_results["p_value"].values)


# ============================================================
# 44. RELATIVE FRONT-BACK GAP
# ============================================================

front_back_results["relative_front_minus_back"] = front_back_results[
    "front_minus_back_mean"
] / front_back_results["mean_back"].replace(
    0,
    np.nan,
)


# ============================================================
# 45. SAVE FRONT-BACK RESULTS
# ============================================================

front_back_results.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_gap_front_vs_back_by_dataset_microenvironment.csv",
    ),
    index=False,
)


# ============================================================
# 46. FRONT-BACK GAP HEATMAP
# ============================================================

save_heatmap(
    front_back_results,
    value_col="front_minus_back_mean",
    output_file=os.path.join(
        OUTDIR,
        "hypoxia_gap_front_vs_back_heatmap.png",
    ),
    title=("Hallmark Hypoxia Gap\n" "Invasive Front − Back"),
    center=0,
)


# ============================================================
# 47. WHOLE-FRONT GAP HEATMAP
# ============================================================

save_heatmap(
    whole_front_results,
    value_col="mean_gap",
    output_file=os.path.join(
        OUTDIR,
        "hypoxia_gap_whole_vs_front_heatmap.png",
    ),
    title=("Hallmark Hypoxia Gap\n" "Whole Tumor − Invasive Front"),
    center=0,
)


# ============================================================
# 49. WHOLE TUMOR HEATMAP
# ============================================================

save_heatmap(
    summary_whole,
    value_col="mean",
    output_file=os.path.join(
        OUTDIR,
        "hallmark_hypoxia_score_heatmap_whole_tumor.png",
    ),
    title=("Mean Hallmark Hypoxia Score\n" "Whole Tumor"),
)


# ============================================================
# 50. FRONT HEATMAP
# ============================================================

save_heatmap(
    summary_front,
    value_col="mean",
    output_file=os.path.join(
        OUTDIR,
        "hallmark_hypoxia_score_heatmap_invasive_front.png",
    ),
    title=("Mean Hallmark Hypoxia Score\n" "Invasive Front"),
)


# ============================================================
# 51. BACK HEATMAP
# ============================================================

save_heatmap(
    summary_back,
    value_col="mean",
    output_file=os.path.join(
        OUTDIR,
        "hallmark_hypoxia_score_heatmap_back.png",
    ),
    title=("Mean Hallmark Hypoxia Score\n" "Back"),
)


# ============================================================
# 52. WHOLE TUMOR VIOLIN
# ============================================================

save_violin(
    whole_cells,
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_violin_whole_tumor_by_microenvironment_dataset.png",
    ),
    ("Hallmark Hypoxia Score\n" "Whole Tumor"),
)


# ============================================================
# 53. FRONT VIOLIN
# ============================================================

save_violin(
    front_cells,
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_violin_invasive_front_by_microenvironment_dataset.png",
    ),
    ("Hallmark Hypoxia Score\n" "Invasive Front"),
)


# ============================================================
# 54. BACK VIOLIN
# ============================================================

save_violin(
    back_cells,
    os.path.join(
        OUTDIR,
        "hallmark_hypoxia_violin_back_by_microenvironment_dataset.png",
    ),
    ("Hallmark Hypoxia Score\n" "Back"),
)


# ============================================================
# 55. FRONT vs BACK LONG-FORM VIOLIN
# ============================================================

front_plot = front_cells[
    [
        DATASET_COL,
        MICROENV_COL,
        "hypoxia_score",
    ]
].copy()

front_plot["region"] = "Invasive Front"


back_plot = back_cells[
    [
        DATASET_COL,
        MICROENV_COL,
        "hypoxia_score",
    ]
].copy()

back_plot["region"] = "Back"


front_back_plot = pd.concat(
    [
        front_plot,
        back_plot,
    ],
    ignore_index=True,
)


if not front_back_plot.empty:

    g = sns.catplot(
        data=front_back_plot,
        x=MICROENV_COL,
        y="hypoxia_score",
        hue="region",
        kind="violin",
        inner="box",
        cut=0,
        height=5,
        aspect=1.5,
    )

    g.set_axis_labels(
        "Microenvironment cluster",
        "Hallmark Hypoxia score",
    )

    g.figure.suptitle(
        "Hallmark Hypoxia Score\n" "Invasive Front vs Back",
        y=1.03,
    )

    g.figure.tight_layout()

    g.savefig(
        os.path.join(
            OUTDIR,
            "hallmark_hypoxia_violin_front_vs_back_by_microenvironment.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

# ============================================================
# 59. SAVE A COMPACT THREE-REGION SUMMARY
# ============================================================

compact_summary = population_summary[
    [
        DATASET_COL,
        MICROENV_COL,
        "population",
        "n",
        "mean",
        "median",
        "std",
    ]
].copy()

compact_summary.to_csv(
    os.path.join(
        OUTDIR,
        "hypoxia_three_region_summary.csv",
    ),
    index=False,
)
