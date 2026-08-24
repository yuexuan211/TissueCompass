import os
import numpy as np
import scanpy as sc
import anndata as ad
from scipy import sparse


# ============================================================
# Settings
# ============================================================

ATERA_FILE = "../fig4/atera.h5ad"
XENIUM_FILE = "xenium.h5ad"
OUTPUT_FILE = "combined.h5ad"

EXCLUDE_DATASET_PREFIX = "zenodo16785315"


# ============================================================
# Helper functions
# ============================================================

def check_obs_names_unique(adata, name):
    """Check whether obs_names are unique."""
    duplicated = adata.obs_names.duplicated()

    n_duplicate = duplicated.sum()

    print(f"\n{name} obs_names:")
    print(f"  Total cells:      {adata.n_obs:,}")
    print(f"  Unique cell IDs:  {adata.obs_names.nunique():,}")
    print(f"  Duplicate rows:   {n_duplicate:,}")

    if n_duplicate > 0:
        duplicated_names = adata.obs_names[duplicated]

        print("  Example duplicated obs_names:")
        for x in duplicated_names[:10]:
            print(f"    {x}")

        raise ValueError(
            f"{name} contains duplicated obs_names. "
            "Fix these before combining."
        )

    print("  ✓ obs_names are unique")


def check_counts_layer(adata, name):
    """
    Check that counts layer:
      1. exists
      2. has correct shape
      3. contains only finite values
      4. contains only non-negative values
      5. contains only integer-valued counts
    """

    print(f"\nChecking counts layer: {name}")

    if "counts" not in adata.layers:
        raise ValueError(
            f"{name} does not contain a 'counts' layer."
        )

    counts = adata.layers["counts"]

    # Check shape
    if counts.shape != adata.shape:
        raise ValueError(
            f"{name} counts shape {counts.shape} "
            f"does not match adata shape {adata.shape}"
        )

    print(f"  Shape: {counts.shape}")
    print(f"  dtype: {counts.dtype}")

    # For sparse matrices, only inspect stored values.
    # Missing entries are implicitly zero.
    if sparse.issparse(counts):
        values = counts.data
        n_stored = len(values)

        print(f"  Stored values: {n_stored:,}")

    else:
        values = np.asarray(counts).ravel()

        print(f"  Total values: {len(values):,}")

    # No values
    if len(values) == 0:
        print("  Layer contains no stored/nonzero values.")
        return

    # Check finite
    if not np.all(np.isfinite(values)):
        n_bad = np.sum(~np.isfinite(values))

        raise ValueError(
            f"{name} counts contains {n_bad:,} NaN/Inf values."
        )

    print("  ✓ All values are finite")

    # Check non-negative
    min_value = values.min()

    print(f"  Minimum: {min_value}")
    print(f"  Maximum: {values.max()}")

    if min_value < 0:
        raise ValueError(
            f"{name} counts contains negative values."
        )

    print("  ✓ All counts are non-negative")

    # Check integer-valued
    integer_mask = values == np.floor(values)

    if not np.all(integer_mask):
        n_noninteger = np.sum(~integer_mask)

        examples = values[~integer_mask][:10]

        print(f"  Non-integer values: {n_noninteger:,}")
        print(f"  Examples: {examples}")

        raise ValueError(
            f"{name} counts contains non-integer values."
        )

    print("  ✓ All counts are integer-valued")


def check_obs_columns(adata1, adata2):
    """Check that the two AnnData objects have the same obs columns."""

    cols1 = list(adata1.obs.columns)
    cols2 = list(adata2.obs.columns)

    print("\n" + "=" * 70)
    print("CHECKING OBS COLUMNS")
    print("=" * 70)

    print(f"ATERA obs columns:  {len(cols1)}")
    print(f"Xenium obs columns: {len(cols2)}")

    if set(cols1) != set(cols2):

        only_atera = sorted(set(cols1) - set(cols2))
        only_xenium = sorted(set(cols2) - set(cols1))

        print("\nColumns only in ATERA:")
        for x in only_atera:
            print(f"  {x}")

        print("\nColumns only in Xenium:")
        for x in only_xenium:
            print(f"  {x}")

        raise ValueError(
            "ATERA and Xenium do not have the same obs columns."
        )

    print("✓ Same obs columns")

    # Make column order identical
    adata2.obs = adata2.obs[cols1]


def check_var_names(adata1, adata2):
    """Report gene/feature overlap."""

    print("\n" + "=" * 70)
    print("CHECKING VAR NAMES")
    print("=" * 70)

    genes1 = set(adata1.var_names)
    genes2 = set(adata2.var_names)

    shared = genes1 & genes2
    only1 = genes1 - genes2
    only2 = genes2 - genes1

    print(f"ATERA features:       {len(genes1):,}")
    print(f"Xenium features:      {len(genes2):,}")
    print(f"Shared features:      {len(shared):,}")
    print(f"ATERA-only features:  {len(only1):,}")
    print(f"Xenium-only features: {len(only2):,}")

    if len(only1) == 0 and len(only2) == 0:
        print("✓ Feature spaces are identical")
    else:
        print("WARNING: Feature spaces are different")


def check_duplicate_var_names(adata, name):
    """Check whether var_names are unique."""

    n_duplicate = adata.var_names.duplicated().sum()

    print(f"\n{name} var_names:")
    print(f"  Total: {adata.n_vars:,}")
    print(f"  Duplicate: {n_duplicate:,}")

    if n_duplicate > 0:
        examples = adata.var_names[
            adata.var_names.duplicated()
        ][:10]

        print("  Examples:")
        for x in examples:
            print(f"    {x}")

        raise ValueError(
            f"{name} contains duplicated var_names."
        )

    print("  ✓ var_names are unique")


# ============================================================
# 1. Load ATERA
# ============================================================

print("=" * 70)
print("LOADING ATERA")
print("=" * 70)

adata_atera = sc.read_h5ad(ATERA_FILE)

print(f"Shape: {adata_atera.shape}")
print(f"Cells: {adata_atera.n_obs:,}")
print(f"Features: {adata_atera.n_vars:,}")


# ============================================================
# 2. Load Xenium
# ============================================================

print("\n" + "=" * 70)
print("LOADING XENIUM")
print("=" * 70)

adata_xenium = sc.read_h5ad(XENIUM_FILE)

print(f"Shape: {adata_xenium.shape}")
print(f"Cells: {adata_xenium.n_obs:,}")
print(f"Features: {adata_xenium.n_vars:,}")


# ============================================================
# 3. Check obs names BEFORE filtering
# ============================================================

print("\n" + "=" * 70)
print("CHECKING INPUT OBS NAMES")
print("=" * 70)

check_obs_names_unique(adata_atera, "ATERA")
check_obs_names_unique(adata_xenium, "Xenium")


# ============================================================
# 4. Check obs columns
# ============================================================

check_obs_columns(
    adata_atera,
    adata_xenium
)


# ============================================================
# 5. Check required dataset column
# ============================================================

if "dataset" not in adata_xenium.obs.columns:
    raise ValueError(
        "Xenium does not contain an obs column named 'dataset'."
    )


# ============================================================
# 6. Exclude Xenium datasets
# ============================================================

print("\n" + "=" * 70)
print("FILTERING XENIUM")
print("=" * 70)

dataset = adata_xenium.obs["dataset"].astype(str)

exclude_mask = dataset.str.startswith(
    EXCLUDE_DATASET_PREFIX
)

n_exclude = int(exclude_mask.sum())

print(f"Xenium cells before filtering: {adata_xenium.n_obs:,}")
print(f"Cells to exclude:              {n_exclude:,}")

if n_exclude > 0:

    print("\nDatasets being excluded:")

    excluded_counts = (
        adata_xenium.obs.loc[
            exclude_mask,
            "dataset"
        ]
        .value_counts()
        .sort_index()
    )

    for dataset_name, count in excluded_counts.items():
        print(f"  {dataset_name}: {count:,}")

# Filter
adata_xenium = adata_xenium[
    ~exclude_mask
].copy()

print(
    f"\nXenium cells after filtering: "
    f"{adata_xenium.n_obs:,}"
)


# ============================================================
# 7. Check obs names AFTER filtering
# ============================================================

print("\n" + "=" * 70)
print("CHECKING OBS NAMES AFTER FILTERING")
print("=" * 70)

check_obs_names_unique(
    adata_xenium,
    "Xenium after filtering"
)


# ============================================================
# 8. Check var names
# ============================================================

check_duplicate_var_names(
    adata_atera,
    "ATERA"
)

check_duplicate_var_names(
    adata_xenium,
    "Xenium"
)

check_var_names(
    adata_atera,
    adata_xenium
)


# ============================================================
# 9. Check counts layers BEFORE combining
# ============================================================

print("\n" + "=" * 70)
print("CHECKING RAW COUNTS")
print("=" * 70)

check_counts_layer(
    adata_atera,
    "ATERA"
)

check_counts_layer(
    adata_xenium,
    "Xenium"
)


# ============================================================
# 10. Check that obs_names don't overlap
# ============================================================

print("\n" + "=" * 70)
print("CHECKING OBS ID OVERLAP")
print("=" * 70)

overlap = (
    adata_atera.obs_names
    .intersection(adata_xenium.obs_names)
)

print(f"Overlapping obs_names: {len(overlap):,}")

if len(overlap) > 0:

    print("\nExample overlapping IDs:")
    for x in overlap[:20]:
        print(f"  {x}")

    raise ValueError(
        "ATERA and Xenium contain overlapping obs_names. "
        "Cannot safely combine without resolving IDs."
    )

print("✓ No overlapping obs_names")


# ============================================================
# 11. Combine
# ============================================================

print("\n" + "=" * 70)
print("COMBINING H5AD FILES")
print("=" * 70)

combined = ad.concat(
    [adata_atera, adata_xenium],
    axis=0,

    # Keep union of features
    join="outer",

    # Check matching metadata where possible
    merge="same",
    uns_merge="same",

    # Add source column
    label="source",
    keys=["atera", "xenium"],

    # Do not modify obs_names
    index_unique=None,
)


print("\nCombined shape:")
print(f"  Cells:    {combined.n_obs:,}")
print(f"  Features: {combined.n_vars:,}")


# ============================================================
# 12. Check combined obs_names
# ============================================================

print("\n" + "=" * 70)
print("CHECKING COMBINED OBS NAMES")
print("=" * 70)

check_obs_names_unique(
    combined,
    "Combined"
)


# ============================================================
# 13. Check combined counts
# ============================================================

print("\n" + "=" * 70)
print("CHECKING COMBINED COUNTS")
print("=" * 70)

check_counts_layer(
    combined,
    "Combined"
)


# ============================================================
# 14. Check source counts
# ============================================================

print("\n" + "=" * 70)
print("COMBINED CELL COUNTS")
print("=" * 70)

print(
    combined.obs["source"]
    .value_counts()
    .to_string()
)


# ============================================================
# 15. Final summary
# ============================================================

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"ATERA cells:       {adata_atera.n_obs:,}")
print(f"Xenium cells:      {adata_xenium.n_obs:,}")
print(f"Combined cells:    {combined.n_obs:,}")
print(f"Combined features: {combined.n_vars:,}")

print(
    f"\nCombined obs_names unique: "
    f"{combined.obs_names.is_unique}"
)

print(
    f"Combined counts layer: "
    f"{'integer' if 'counts' in combined.layers else 'MISSING'}"
)


# ============================================================
# 16. Save
# ============================================================

print("\n" + "=" * 70)
print("SAVING")
print("=" * 70)

print(f"Output: {OUTPUT_FILE}")

combined.write_h5ad(
    OUTPUT_FILE,
    compression="gzip"
)

print("\n✓ Successfully saved:")
print(os.path.abspath(OUTPUT_FILE))
