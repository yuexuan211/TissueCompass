import os
import scanpy as sc

# =========================================================
# Output directory
# =========================================================

gsm_path = "."

outdir = os.path.join(gsm_path, "xenium_output")

os.makedirs(outdir, exist_ok=True)

sc.settings.figdir = outdir

sc.settings.set_figure_params(
    dpi=100,
    dpi_save=300,
    facecolor="white"
)

# =========================================================
# Load combined AnnData
# =========================================================

adata = sc.read_h5ad("invasion.h5ad")


# =========================================================
# Calculate QC metrics
# =========================================================

print("\n==============================")
print("Calculating QC metrics")
print("==============================")

sc.pp.calculate_qc_metrics(adata, inplace=True)

# =========================================================
# QC plots BEFORE filtering
# =========================================================

print("\n==============================")
print("QC plots before filtering")
print("==============================")

sc.pl.violin(
    adata,
    ["total_counts"],
    groupby="dataset",
    rotation=90,
    save="_total_counts_before_filtering.png"
)

sc.pl.violin(
    adata,
    ["n_genes_by_counts"],
    groupby="dataset",
    rotation=90,
    save="_n_genes_before_filtering.png"
)

# =========================================================
# Filter low-quality cells
# =========================================================

print("\n==============================")
print("Filtering cells")
print("==============================")

print(f"Cells before filtering: {adata.n_obs}")

adata = adata[
    (adata.obs["total_counts"] >= 30) &
    (adata.obs["n_genes_by_counts"] >= 20)
].copy()
adata.layers["counts"] = adata.X.copy()
print(f"Cells after filtering: {adata.n_obs}")

# =========================================================
# QC plots AFTER filtering
# =========================================================

print("\n==============================")
print("QC plots after filtering")
print("==============================")

sc.pl.violin(
    adata,
    ["total_counts"],
    groupby="dataset",
    rotation=90,
    save="_total_counts_after_filtering.png"
)

sc.pl.violin(
    adata,
    ["n_genes_by_counts"],
    groupby="dataset",
    rotation=90,
    save="_n_genes_after_filtering.png"
)

# =========================================================
# Normalize
# =========================================================

print("\n==============================")
print("Normalizing")
print("==============================")

sc.pp.normalize_total(
    adata,
    target_sum=1e4
)

sc.pp.log1p(adata)



# =========================================================
# Highly variable genes
# =========================================================

print("\n==============================")
print("Finding HVGs")
print("==============================")

sc.pp.highly_variable_genes(
    adata,
    n_top_genes=2000,
    flavor="seurat_v3",
    batch_key="dataset",
    layer="counts"
)

print(f"Number of HVGs: {adata.var.highly_variable.sum()}")

# Plot HVGs
sc.pl.highly_variable_genes(
    adata,
    save="_highly_variable_genes.png"
)

# =========================================================
# Create HVG object for dimensional reduction
# =========================================================

adata_hvg = adata[:, adata.var.highly_variable].copy()

print(adata_hvg)

# =========================================================
# Scale
# =========================================================

print("\n==============================")
print("Scaling")
print("==============================")

sc.pp.scale(
    adata_hvg,
    max_value=10
)

# =========================================================
# PCA
# =========================================================

print("\n==============================")
print("Running PCA")
print("==============================")

sc.tl.pca(
    adata_hvg,
    svd_solver="arpack"
)

# PCA variance ratio
sc.pl.pca_variance_ratio(
    adata_hvg,
    log=True,
    save="_pca_variance_ratio.png"
)

# PCA colored by sample
sc.pl.pca(
    adata_hvg,
    color="dataset",
    save="_pca_dataset.png"
)

# =========================================================
# Neighbors
# =========================================================

print("\n==============================")
print("Computing neighbors")
print("==============================")

sc.pp.neighbors(
    adata_hvg,
    n_neighbors=15,
    n_pcs=30
)

# =========================================================
# UMAP
# =========================================================

print("\n==============================")
print("Running UMAP")
print("==============================")

sc.tl.umap(adata_hvg)

# =========================================================
# Leiden clustering
# =========================================================

print("\n==============================")
print("Running Leiden clustering")
print("==============================")

sc.tl.leiden(
    adata_hvg,
    resolution=0.5
)

# =========================================================
# Transfer results back to full adata
# =========================================================

print("\n==============================")
print("Transferring clustering results")
print("==============================")

adata.obs["leiden"] = adata_hvg.obs["leiden"].values

adata.obsm["X_umap"] = adata_hvg.obsm["X_umap"]

adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]

adata.uns["neighbors"] = adata_hvg.uns["neighbors"]

adata.uns["leiden"] = adata_hvg.uns["leiden"]

# =========================================================
# UMAP visualization
# =========================================================

sc.pl.umap(
    adata,
    color=["leiden"],
    save="_umap_leiden.png"
)

# =========================================================
# Marker genes
# =========================================================

print("\n==============================")
print("Finding marker genes")
print("==============================")

sc.tl.rank_genes_groups(
    adata,
    groupby="leiden",
    method="wilcoxon"
)

# =========================================================
# Plot marker genes
# =========================================================

sc.pl.rank_genes_groups(
    adata,
    n_genes=20,
    sharey=False,
    save="_marker_genes.png"
)

# =========================================================
# Save full marker table
# =========================================================

print("\n==============================")
print("Saving marker genes")
print("==============================")

marker_df = sc.get.rank_genes_groups_df(
    adata,
    group=None
)

marker_csv = os.path.join(
    outdir,
    "marker_genes.csv"
)

marker_df.to_csv(
    marker_csv,
    index=False
)

print(f"Saved marker table:\n{marker_csv}")

# =========================================================
# Sort markers within cluster
# =========================================================

df_sorted = marker_df.sort_values(
    ["group", "scores"],
    ascending=[True, False]
)

# =========================================================
# Top 30 markers per cluster
# =========================================================

top30 = (
    df_sorted
    .groupby("group")
    .head(30)
)

print(f"Top30 shape: {top30.shape}")

# =========================================================
# Save top30 markers
# =========================================================

top30_path = os.path.join(
    outdir,
    "top30_DEGs_per_cluster.csv"
)

top30.to_csv(
    top30_path,
    index=False
)

print(f"Saved top30 markers:\n{top30_path}")

# =========================================================
# Save clustered AnnData
# =========================================================

print("\n==============================")
print("Saving outputs")
print("==============================")

adata.write_h5ad(
    os.path.join(outdir, "combined_xenium_clustered.h5ad")
)

print("\nDone.")
print(f"\nAll outputs saved to:\n{outdir}")
