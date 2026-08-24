import os
import numpy as np
import scanpy as sc
import anndata as ad
from scipy import sparse


# ==========================================================
# Settings
# ==========================================================

FOLDER = "/rsrch5/scratch/leuk-rsrch/yxuan/invasion"
OUTPUT_FILE = "invasion.h5ad"

obs_cols = [
    "dataset",
    "global_x",
    "global_y",
    "is_polarized",
    "score",
    "direction_rad",
]


# ==========================================================
# Function: check integer-valued matrix
# ==========================================================

def check_integer_counts(matrix, name):

    print()
    print("-" * 70)
    print(f"Checking counts: {name}")
    print("-" * 70)

    print("Type:", type(matrix))
    print("Dtype:", matrix.dtype)
    print("Shape:", matrix.shape)

    # ------------------------------------------------------
    # Sparse matrix
    # ------------------------------------------------------

    if sparse.issparse(matrix):

        values = matrix.data

        print("Sparse:", True)
        print("Non-zero values:", matrix.nnz)

    # ------------------------------------------------------
    # Dense matrix
    # ------------------------------------------------------

    else:

        values = np.asarray(matrix).ravel()

        print("Sparse:", False)

    # ------------------------------------------------------
    # Empty matrix
    # ------------------------------------------------------

    if values.size == 0:

        print("No stored values.")
        print("Integer-valued: True")

        return True

    # ------------------------------------------------------
    # Basic statistics
    # ------------------------------------------------------

    print("Minimum:", values.min())
    print("Maximum:", values.max())

    # ------------------------------------------------------
    # NaN / Inf
    # ------------------------------------------------------

    has_nan = np.isnan(values).any()
    has_inf = np.isinf(values).any()

    print("Contains NaN:", has_nan)
    print("Contains Inf:", has_inf)

    if has_nan or has_inf:

        print(
            "ERROR: NaN or Inf detected."
        )

        return False

    # ------------------------------------------------------
    # Negative values
    # ------------------------------------------------------

    has_negative = values.min() < 0

    print(
        "Contains negative values:",
        has_negative
    )

    if has_negative:

        print(
            "ERROR: Negative values detected."
        )

        return False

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

        bad_values = values[
            ~integer_mask
        ]

        print(
            "Number of non-integer values:",
            len(bad_values)
        )

        print(
            "First 20 non-integer values:"
        )

        print(
            bad_values[:20]
        )

        return False

    print(
        "PASS: matrix contains non-negative integer-valued counts."
    )

    return True


# ==========================================================
# Load all h5ad files
# ==========================================================

adatas = []

files = sorted(
    os.listdir(FOLDER)
)


for file in files:

    if not file.endswith(".h5ad"):
        continue

    # ------------------------------------------------------
    # Skip output file
    # ------------------------------------------------------

    if file == OUTPUT_FILE:
        continue

    path = os.path.join(
        FOLDER,
        file
    )

    print()
    print("=" * 70)
    print(f"READING: {file}")
    print("=" * 70)

    try:

        adata = sc.read_h5ad(
            path
        )

    except Exception as e:

        print(
            f"Skipping {file}"
        )

        print(
            f"Could not read file: {e}"
        )

        continue

    print(
        "Loaded:",
        adata
    )


    # ======================================================
    # Check required columns
    # ======================================================

    missing = [
        x
        for x in obs_cols
        if x not in adata.obs.columns
    ]

    if missing:

        print(
            f"Skipping {file}"
        )

        print(
            f"Missing columns: {missing}"
        )

        continue


    # ======================================================
    # Check original X BEFORE any modification
    # ======================================================

    print()
    print(
        "Checking adata.X before creating counts layer..."
    )

    x_is_integer = check_integer_counts(
        adata.X,
        f"{file} - adata.X"
    )

    if not x_is_integer:

        raise ValueError(
            f"\nERROR: {file} has non-integer values in adata.X.\n"
            "Cannot safely create a raw counts layer from adata.X."
        )


    # ======================================================
    # Create raw counts layer
    # ======================================================

    print()
    print(
        "Creating layers['counts']..."
    )

    adata.layers["counts"] = adata.X.copy()


    # ======================================================
    # Verify newly created counts layer
    # ======================================================

    counts_is_integer = check_integer_counts(
        adata.layers["counts"],
        f"{file} - layers['counts']"
    )

    if not counts_is_integer:

        raise ValueError(
            f"\nERROR: Failed integer check for "
            f"layers['counts'] in {file}."
        )


    # ======================================================
    # Keep only selected metadata
    # ======================================================

    adata.obs = adata.obs[
        obs_cols
    ].copy()


    # ======================================================
    # Check original obs_names
    # ======================================================

    if adata.obs_names.duplicated().any():

        print(
            f"Skipping {file}"
        )

        print(
            "Duplicate obs_names detected within this file."
        )

        continue


    # ======================================================
    # Add dataset prefix to obs_names
    # ======================================================

    datasets = (
        adata.obs["dataset"]
        .astype(str)
    )

    unique_datasets = (
        datasets.unique()
    )

    # ------------------------------------------------------
    # Make sure this file contains exactly one dataset
    # ------------------------------------------------------

    if len(unique_datasets) != 1:

        raise ValueError(
            f"{file} contains multiple dataset values: "
            f"{unique_datasets.tolist()}"
        )

    dataset_name = (
        unique_datasets[0]
    )

    print(
        "Dataset:",
        dataset_name
    )

    print(
        "Cells by dataset:"
    )

    print(
        adata.obs["dataset"].value_counts()
    )


    # ======================================================
    # Prefix obs_names
    # ======================================================

    adata.obs_names = (
        dataset_name
        + "_"
        + adata.obs_names.astype(str)
    )


    # ======================================================
    # Check prefixed obs_names
    # ======================================================

    if adata.obs_names.duplicated().any():

        duplicated = (
            adata.obs_names[
                adata.obs_names.duplicated()
            ]
        )

        print(
            "Duplicate obs_names after adding "
            "dataset prefix:"
        )

        print(
            duplicated[:20].tolist()
        )

        continue


    # ======================================================
    # Print information
    # ======================================================

    print(
        "Cells:",
        adata.n_obs
    )

    print(
        "Genes:",
        adata.n_vars
    )

    print(
        "Example obs_names:",
        adata.obs_names[:5].tolist()
    )

    print(
        "Layers:",
        list(adata.layers.keys())
    )


    # ======================================================
    # Store
    # ======================================================

    adatas.append(
        adata
    )


# ==========================================================
# Check
# ==========================================================

if len(adatas) == 0:

    raise RuntimeError(
        "No H5AD files were successfully loaded."
    )


print()
print("=" * 70)
print("FILES TO MERGE")
print("=" * 70)

print(
    "Number of files:",
    len(adatas)
)


# ==========================================================
# Check that all files have same genes
# ==========================================================

print()
print("=" * 70)
print("GENE CHECK")
print("=" * 70)

for i, a in enumerate(adatas):

    print(
        f"File {i}: "
        f"{a.n_vars:,} genes"
    )


# ==========================================================
# Merge
# ==========================================================

print()
print("=" * 70)
print("MERGING DATASETS")
print("=" * 70)

combined = ad.concat(
    adatas,
    join="outer",
    merge="same",
    fill_value=0,
)


# ==========================================================
# Final information
# ==========================================================

print()
print("=" * 70)
print("FINAL DATASET")
print("=" * 70)

print(
    combined
)

print(
    f"Cells: {combined.n_obs:,}"
)

print(
    f"Genes: {combined.n_vars:,}"
)

print(
    "Layers:",
    list(combined.layers.keys())
)


# ==========================================================
# Check duplicate cells
# ==========================================================

if combined.obs_names.duplicated().any():

    duplicated = (
        combined.obs_names[
            combined.obs_names.duplicated()
        ]
    )

    print()
    print(
        "Duplicate obs_names:"
    )

    print(
        duplicated[:20].tolist()
    )

    raise ValueError(
        "Duplicate obs_names found after merging."
    )


# ==========================================================
# Check final counts layer
# ==========================================================

if "counts" not in combined.layers:

    raise ValueError(
        "ERROR: layers['counts'] is missing "
        "after merging."
    )


print()
print("=" * 70)
print("FINAL COUNTS CHECK")
print("=" * 70)

final_counts_ok = check_integer_counts(
    combined.layers["counts"],
    "combined.layers['counts']"
)

if not final_counts_ok:

    raise ValueError(
        "ERROR: Final counts layer is not "
        "non-negative integer-valued."
    )


# ==========================================================
# Compare X and counts
# ==========================================================

print()
print("=" * 70)
print("FINAL X INFORMATION")
print("=" * 70)

print(
    "X type:",
    type(combined.X)
)

print(
    "X dtype:",
    combined.X.dtype
)

print(
    "X shape:",
    combined.X.shape
)

print()
print(
    "counts type:",
    type(combined.layers["counts"])
)

print(
    "counts dtype:",
    combined.layers["counts"].dtype
)

print(
    "counts shape:",
    combined.layers["counts"].shape
)


# ==========================================================
# Save
# ==========================================================

combined.write_h5ad(
    OUTPUT_FILE
)


# ==========================================================
# Reload and verify saved file
# ==========================================================

print()
print("=" * 70)
print("RELOADING SAVED FILE")
print("=" * 70)

check = sc.read_h5ad(
    OUTPUT_FILE
)

print(
    check
)

print(
    "Layers:",
    list(check.layers.keys())
)


# ==========================================================
# Final verification after writing to disk
# ==========================================================

if "counts" not in check.layers:

    raise ValueError(
        "ERROR: counts layer missing after saving/reloading."
    )

saved_counts_ok = check_integer_counts(
    check.layers["counts"],
    "RELOADED invasion.h5ad - layers['counts']"
)

if not saved_counts_ok:

    raise ValueError(
        "ERROR: counts layer failed integer check "
        "after saving/reloading."
    )


print()
print("=" * 70)
print("SUCCESS")
print("=" * 70)

print(
    f"Saved to: {OUTPUT_FILE}"
)

print(
    "Raw counts layer exists: YES"
)

print(
    "Raw counts are non-negative integer-valued: YES"
)

print(
    f"Final cells: {check.n_obs:,}"
)

print(
    f"Final genes: {check.n_vars:,}"
)