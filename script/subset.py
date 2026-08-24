import scanpy as sc
import numpy as np
from scipy import sparse


# ==========================================================
# Load data
# ==========================================================

adata = sc.read_h5ad(
    "xenium_output/combined_xenium_clustered.h5ad"
)


# ==========================================================
# Define cell types
# ==========================================================

immune_cell_types = [
    "t",
    "macrophage",
]

stromal_cell_types = [
    "caf",
    "endothelial",
    "stromal",
]

tumor_cell_types = [
    "tumor",
]


# ==========================================================
# Subset
# ==========================================================

immune_adata = adata[
    adata.obs["cell_type"].isin(immune_cell_types)
].copy()

stromal_adata = adata[
    adata.obs["cell_type"].isin(stromal_cell_types)
].copy()

tumor_adata = adata[
    adata.obs["cell_type"].isin(tumor_cell_types)
].copy()


# ==========================================================
# Save
# ==========================================================

immune_adata.write_h5ad(
    "immune.h5ad"
)

stromal_adata.write_h5ad(
    "stromal.h5ad"
)

tumor_adata.write_h5ad(
    "tumor.h5ad"
)


# ==========================================================
# Check cell types
# ==========================================================

print("Immune cells:")
print(
    immune_adata.obs["cell_type"].value_counts()
)

print("\nStromal cells:")
print(
    stromal_adata.obs["cell_type"].value_counts()
)

print("\nTumor cells:")
print(
    tumor_adata.obs["cell_type"].value_counts()
)


# ==========================================================
# Check obs columns
# ==========================================================

print("\n========== Immune obs columns ==========")
print(
    immune_adata.obs.columns.tolist()
)

print("\n========== Stromal obs columns ==========")
print(
    stromal_adata.obs.columns.tolist()
)

print("\n========== Tumor obs columns ==========")
print(
    tumor_adata.obs.columns.tolist()
)


# ==========================================================
# Check basic AnnData structure
# ==========================================================

print("\n========== AnnData ==========")
print(adata)


print("\n========== obs columns ==========")
print(
    adata.obs.columns.tolist()
)


print("\n========== obs shape ==========")
print(
    adata.obs.shape
)


print("\n========== obs head ==========")
print(
    adata.obs.head()
)


# ==========================================================
# Check layers
# ==========================================================

print("\n========== layers ==========")
print(
    list(adata.layers.keys())
)


# ==========================================================
# Function to check whether counts are integer-valued
# ==========================================================

def check_counts_integer(adata, name):

    print("\n" + "=" * 70)
    print(f"COUNTS CHECK: {name}")
    print("=" * 70)

    if "counts" not in adata.layers:

        print(
            "WARNING: layers['counts'] does NOT exist"
        )

        return

    counts = adata.layers["counts"]

    print(
        "Shape:",
        counts.shape
    )

    print(
        "Type:",
        type(counts)
    )

    print(
        "Dtype:",
        counts.dtype
    )

    # ------------------------------------------------------
    # Get stored values
    #
    # For sparse matrices, .data contains the non-zero
    # values only.
    # ------------------------------------------------------

    if sparse.issparse(counts):

        print(
            "Sparse matrix: YES"
        )

        print(
            "Number of non-zero values:",
            counts.nnz
        )

        values = counts.data

    else:

        print(
            "Sparse matrix: NO"
        )

        values = np.asarray(counts).ravel()

    # ------------------------------------------------------
    # Empty matrix
    # ------------------------------------------------------

    if values.size == 0:

        print(
            "No stored values."
        )

        print(
            "Integer check: PASS"
        )

        return

    # ------------------------------------------------------
    # Basic statistics
    # ------------------------------------------------------

    print(
        "Minimum value:",
        values.min()
    )

    print(
        "Maximum value:",
        values.max()
    )

    # ------------------------------------------------------
    # Integer check
    # ------------------------------------------------------

    integer_mask = np.isclose(
        values,
        np.round(values)
    )

    is_integer = integer_mask.all()

    print(
        "All values integer-valued:",
        is_integer
    )

    # ------------------------------------------------------
    # Show problematic values
    # ------------------------------------------------------

    if not is_integer:

        non_integer_values = values[
            ~integer_mask
        ]

        print(
            "\nWARNING: Non-integer values detected!"
        )

        print(
            "Number of non-integer values:",
            len(non_integer_values)
        )

        print(
            "First 20 non-integer values:"
        )

        print(
            non_integer_values[:20]
        )

    else:

        print(
            "PASS: counts contains only integer-valued values."
        )

    # ------------------------------------------------------
    # Negative value check
    # ------------------------------------------------------

    has_negative = (
        values.min() < 0
    )

    print(
        "Contains negative values:",
        has_negative
    )

    if has_negative:

        print(
            "WARNING: counts contains negative values!"
        )

    # ------------------------------------------------------
    # NaN / Inf check
    # ------------------------------------------------------

    has_nan = np.isnan(values).any()
    has_inf = np.isinf(values).any()

    print(
        "Contains NaN:",
        has_nan
    )

    print(
        "Contains Inf:",
        has_inf
    )

    if has_nan or has_inf:

        print(
            "WARNING: NaN or Inf detected!"
        )


# ==========================================================
# Check counts in original data
# ==========================================================

check_counts_integer(
    adata,
    "Original combined_xenium_clustered.h5ad"
)


# ==========================================================
# Check counts in immune subset
# ==========================================================

check_counts_integer(
    immune_adata,
    "immune_adata"
)


# ==========================================================
# Check counts in stromal subset
# ==========================================================

check_counts_integer(
    stromal_adata,
    "stromal_adata"
)


# ==========================================================
# Check counts in tumor subset
# ==========================================================

check_counts_integer(
    tumor_adata,
    "tumor_adata"
)


# ==========================================================
# Check X
# ==========================================================

print("\n" + "=" * 70)
print("X MATRIX")
print("=" * 70)

print(
    "Shape:",
    adata.X.shape
)

print(
    "Type:",
    type(adata.X)
)

print(
    "Dtype:",
    adata.X.dtype
)


# ==========================================================
# Compare X vs counts
# ==========================================================

print("\n" + "=" * 70)
print("X vs COUNTS")
print("=" * 70)

if "counts" in adata.layers:

    counts = adata.layers["counts"]

    if sparse.issparse(adata.X):

        x_values = adata.X.data

    else:

        x_values = np.asarray(
            adata.X
        ).ravel()

    if sparse.issparse(counts):

        count_values = counts.data

    else:

        count_values = np.asarray(
            counts
        ).ravel()

    if x_values.size > 0:

        print(
            "Example X values:"
        )

        print(
            x_values[:20]
        )

    if count_values.size > 0:

        print(
            "\nExample counts values:"
        )

        print(
            count_values[:20]
        )

print("\nDone.")