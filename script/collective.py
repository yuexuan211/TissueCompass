import scanpy as sc

H5AD = "tumor_with_migration_clusters.h5ad"
SAMPLE_COL = "dataset"

adata = sc.read_h5ad(H5AD)

adata.obs["collective_migration"] = False

for sample, obs in adata.obs.groupby(SAMPLE_COL, observed=False):

    print(f"Processing {sample}")

    # Only significant clusters
    cluster_info = (
        obs.loc[
            obs["migration_cluster"] != "-1",
            ["migration_cluster", "cluster_n_cells"]
        ]
        .drop_duplicates(subset="migration_cluster")
    )

    # Keep clusters with >20 cells
    cluster_info = cluster_info[
        cluster_info["cluster_n_cells"] > 10
    ]

    # Largest first
    cluster_info = cluster_info.sort_values(
        "cluster_n_cells",
        ascending=False
    )

    # Top 50 (or fewer)
    top_clusters = cluster_info.head(5000)["migration_cluster"]

    print(
        f"Keeping {len(top_clusters)} clusters "
        f"out of {len(cluster_info)} significant clusters"
    )

    mask = (
        (adata.obs[SAMPLE_COL] == sample) &
        (adata.obs["migration_cluster"].isin(top_clusters))
    )

    adata.obs.loc[mask, "collective_migration"] = True

print(
    f"Total collective migration cells: "
    f"{adata.obs['collective_migration'].sum()}"
)

adata.write("xenium_with_collective_migration.h5ad")
