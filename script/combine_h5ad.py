#!/usr/bin/env python3

import anndata as ad
import numpy as np


# ============================================================
# Input / output
# ============================================================

IMMUNE_H5AD = "immune.h5ad"
STROMAL_H5AD = "stromal.h5ad"
TUMOR_H5AD = "tumor.h5ad"

OUTPUT_H5AD = "invasion.h5ad"


# ============================================================
# OBS columns to keep
# ============================================================

KEEP_OBS = [
    "cell_type",
    "cell_type_clean",
    "dataset",
    "direction_rad",
    "global_x",
    "global_y",
    "is_polarized",
    "score",
]


# ============================================================
# Load
# ============================================================

print("Loading H5AD files...")

immune = ad.read_h5ad(IMMUNE_H5AD)
stromal = ad.read_h5ad(STROMAL_H5AD)
tumor = ad.read_h5ad(TUMOR_H5AD)

print()
print("Input dimensions:")
print(f"  Immune : {immune.n_obs} cells × {immune.n_vars} genes")
print(f"  Stromal: {stromal.n_obs} cells × {stromal.n_vars} genes")
print(f"  Tumor  : {tumor.n_obs} cells × {tumor.n_vars} genes")


# ============================================================
# Check genes are exactly the same
# ============================================================

print("\nChecking genes...")

if not immune.var_names.equals(stromal.var_names):
    raise RuntimeError("Immune and stromal genes are not identical.")

if not immune.var_names.equals(tumor.var_names):
    raise RuntimeError("Immune and tumor genes are not identical.")

print("  PASS: all three files have identical var_names.")


# ============================================================
# Check requested obs columns
# ============================================================

print("\nChecking requested obs columns...")

for name, adata in [
    ("immune", immune),
    ("stromal", stromal),
    ("tumor", tumor),
]:
    missing = [x for x in KEEP_OBS if x not in adata.obs.columns]

    if missing:
        raise RuntimeError(
            f"{name} is missing obs columns: {missing}"
        )

    print(f"  {name}: all requested columns present")


# ============================================================
# Check obs_names
# ============================================================

print("\nChecking obs_names...")

for name, adata in [
    ("immune", immune),
    ("stromal", stromal),
    ("tumor", tumor),
]:
    if not adata.obs_names.is_unique:
        raise RuntimeError(
            f"{name}: obs_names are not unique."
        )

    print(f"  {name}: unique")


# Check cross-file overlap
all_names = (
    list(immune.obs_names)
    + list(stromal.obs_names)
    + list(tumor.obs_names)
)

if len(all_names) != len(set(all_names)):
    raise RuntimeError(
        "obs_names overlap between files. "
        "Cannot preserve obs_names without modification."
    )

print("  PASS: no obs_name overlap between files.")


# ============================================================
# Keep ONLY the requested obs columns
# ============================================================

immune.obs = immune.obs[KEEP_OBS].copy()
stromal.obs = stromal.obs[KEEP_OBS].copy()
tumor.obs = tumor.obs[KEEP_OBS].copy()


# ============================================================
# Record original layer information
# ============================================================

print("\nInput layers:")

for name, adata in [
    ("immune", immune),
    ("stromal", stromal),
    ("tumor", tumor),
]:
    print(f"\n{name}:")
    print(f"  X: {adata.X.shape}")

    for layer_name, layer in adata.layers.items():
        print(f"  layer '{layer_name}': {layer.shape}")


# ============================================================
# Concatenate
# ============================================================

print("\nCombining...")

combined = ad.concat(
    [immune, stromal, tumor],
    axis=0,
    join="inner",
    merge="same",
    index_unique=None,
)


# ============================================================
# Check final dimensions
# ============================================================

expected_cells = (
    immune.n_obs +
    stromal.n_obs +
    tumor.n_obs
)

if combined.n_obs != expected_cells:
    raise RuntimeError(
        f"Unexpected cell count: "
        f"{combined.n_obs} vs {expected_cells}"
    )

if combined.n_vars != immune.n_vars:
    raise RuntimeError(
        "Unexpected number of genes after combination."
    )


# ============================================================
# Check obs columns
# ============================================================

print("\nFinal obs columns:")

print(list(combined.obs.columns))

if list(combined.obs.columns) != KEEP_OBS:
    raise RuntimeError(
        "Final obs columns are not the requested 8 columns."
    )


# ============================================================
# Check obs_names were preserved
# ============================================================

expected_obs_names = (
    list(immune.obs_names)
    + list(stromal.obs_names)
    + list(tumor.obs_names)
)

if list(combined.obs_names) != expected_obs_names:
    raise RuntimeError(
        "obs_names were changed during concatenation."
    )

print("\nobs_names: PASS")


# ============================================================
# Print first 20 obs_names
# ============================================================

print("\nFirst 20 obs_names:")

for i, name in enumerate(combined.obs_names[:20], 1):
    print(f"{i:2d}. {name}")


# ============================================================
# Check dataset column
# ============================================================

print("\nDataset column:")

print(combined.obs["dataset"].value_counts(dropna=False))


# ============================================================
# Check X
# ============================================================

print("\nFinal X:")
print(f"  shape = {combined.X.shape}")


# ============================================================
# Check layers
# ============================================================

print("\nFinal layers:")

for layer_name, layer in combined.layers.items():

    print(
        f"  {layer_name}: "
        f"shape={layer.shape}"
    )

    if layer.shape != combined.X.shape:
        raise RuntimeError(
            f"Layer '{layer_name}' does not have the same "
            f"shape as X."
        )
# ============================================================
# Check layer counts were integrated correctly
# ============================================================

print("\nChecking layer integration...")

for layer_name in immune.layers.keys():

    print(f"\nLayer: {layer_name}")

    immune_layer = immune.layers[layer_name]
    stromal_layer = stromal.layers[layer_name]
    tumor_layer = tumor.layers[layer_name]

    combined_layer = combined.layers[layer_name]

    # Expected shape
    expected_shape = (
        immune.n_obs + stromal.n_obs + tumor.n_obs,
        immune.n_vars,
    )

    print(f"  Expected shape: {expected_shape}")
    print(f"  Actual shape  : {combined_layer.shape}")

    if combined_layer.shape != expected_shape:
        raise RuntimeError(
            f"Layer '{layer_name}' has incorrect shape."
        )

    # Extract corresponding blocks from combined layer
    n1 = immune.n_obs
    n2 = stromal.n_obs

    combined_immune = combined_layer[:n1]
    combined_stromal = combined_layer[n1:n1 + n2]
    combined_tumor = combined_layer[n1 + n2:]

    # Compare values
    def layers_equal(a, b):
        if hasattr(a, "toarray"):
            a = a.toarray()
        else:
            a = np.asarray(a)

        if hasattr(b, "toarray"):
            b = b.toarray()
        else:
            b = np.asarray(b)

        return np.array_equal(a, b, equal_nan=True)

    if not layers_equal(combined_immune, immune_layer):
        raise RuntimeError(
            f"Layer '{layer_name}': immune counts changed."
        )

    if not layers_equal(combined_stromal, stromal_layer):
        raise RuntimeError(
            f"Layer '{layer_name}': stromal counts changed."
        )

    if not layers_equal(combined_tumor, tumor_layer):
        raise RuntimeError(
            f"Layer '{layer_name}': tumor counts changed."
        )

    print("  Immune : PASS")
    print("  Stromal: PASS")
    print("  Tumor  : PASS")
    print("  Overall: PASS")

# ============================================================
# Save
# ============================================================

print(f"\nSaving:")
print(f"  {OUTPUT_H5AD}")

combined.write_h5ad(OUTPUT_H5AD)

print("\nDONE.")