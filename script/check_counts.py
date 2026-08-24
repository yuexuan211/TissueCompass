#!/usr/bin/env python3

import os
import numpy as np
import scanpy as sc
from scipy import sparse


# ============================================================
# Input
# ============================================================

h5ad_file = "invasion.h5ad"


# ============================================================
# Check file
# ============================================================

print("=" * 80)
print("Checking h5ad file")
print("=" * 80)

if not os.path.exists(h5ad_file):
    raise FileNotFoundError(f"File not found: {h5ad_file}")

print(f"[INFO] File: {h5ad_file}")
print(f"[INFO] Size: {os.path.getsize(h5ad_file) / (1024**3):.2f} GB")


# ============================================================
# Load
# ============================================================

print("\n" + "=" * 80)
print("Loading AnnData")
print("=" * 80)

adata = sc.read_h5ad(h5ad_file)

print("[INFO] Loaded successfully")
print(f"[INFO] Shape: {adata.shape}")
print(f"[INFO] Cells: {adata.n_obs:,}")
print(f"[INFO] Genes: {adata.n_vars:,}")


# ============================================================
# Check layers
# ============================================================

print("\n" + "=" * 80)
print("Layers")
print("=" * 80)

print(f"[INFO] Available layers: {list(adata.layers.keys())}")

if "counts" not in adata.layers:
    print("\n[RESULT] counts layer: NOT FOUND")
else:
    print("\n[RESULT] counts layer: FOUND")

    counts = adata.layers["counts"]

    print(f"[INFO] counts shape: {counts.shape}")

    # --------------------------------------------------------
    # Sparse / dense
    # --------------------------------------------------------

    if sparse.issparse(counts):
        print("[INFO] counts storage: SPARSE")
        print(f"[INFO] sparse format: {counts.getformat()}")
        print(f"[INFO] dtype: {counts.dtype}")
        print(f"[INFO] nonzero entries: {counts.nnz:,}")

        data = counts.data

        if data.size == 0:
            print("[INFO] counts contains no nonzero values.")
            is_integer = True
        else:
            min_value = data.min()
            max_value = data.max()

            print(f"[INFO] nonzero min: {min_value}")
            print(f"[INFO] nonzero max: {max_value}")

            is_integer = np.all(np.equal(data, np.floor(data)))

    else:
        print("[INFO] counts storage: DENSE")
        print(f"[INFO] dtype: {counts.dtype}")

        min_value = np.min(counts)
        max_value = np.max(counts)

        print(f"[INFO] min: {min_value}")
        print(f"[INFO] max: {max_value}")

        is_integer = np.all(np.equal(counts, np.floor(counts)))


    # --------------------------------------------------------
    # Integer check
    # --------------------------------------------------------

    print("\n" + "-" * 80)
    print("Integer check")
    print("-" * 80)

    if np.issubdtype(counts.dtype, np.integer):
        print("[RESULT] counts dtype is an INTEGER dtype.")
        print("[RESULT] counts are integer-valued: YES")
    else:
        print("[INFO] counts dtype is NOT an integer dtype.")

        if is_integer:
            print("[RESULT] counts are nevertheless integer-valued: YES")
            print("[INFO] The values are integers even though the storage dtype is float.")
        else:
            print("[RESULT] counts are integer-valued: NO")
            print("[WARNING] counts contains non-integer values.")


# ============================================================
# Check adata.X
# ============================================================

print("\n" + "=" * 80)
print("Checking adata.X")
print("=" * 80)

X = adata.X

if sparse.issparse(X):
    print("[INFO] X storage: SPARSE")
    print(f"[INFO] X format: {X.getformat()}")
    print(f"[INFO] X dtype: {X.dtype}")
    print(f"[INFO] X nonzero entries: {X.nnz:,}")

    x_data = X.data

    if x_data.size == 0:
        x_integer = True
        print("[INFO] X contains no nonzero values.")
    else:
        print(f"[INFO] X nonzero min: {x_data.min()}")
        print(f"[INFO] X nonzero max: {x_data.max()}")

        x_integer = np.all(
            np.equal(x_data, np.floor(x_data))
        )

else:
    print("[INFO] X storage: DENSE")
    print(f"[INFO] X dtype: {X.dtype}")
    print(f"[INFO] X min: {np.min(X)}")
    print(f"[INFO] X max: {np.max(X)}")

    x_integer = np.all(
        np.equal(X, np.floor(X))
    )


if np.issubdtype(X.dtype, np.integer):
    print("[RESULT] X dtype is an INTEGER dtype.")
    print("[RESULT] X is integer-valued: YES")
else:
    print("[INFO] X dtype is NOT an integer dtype.")

    if x_integer:
        print("[RESULT] X is nevertheless integer-valued: YES")
    else:
        print("[RESULT] X is integer-valued: NO")


# ============================================================
# Compare X and counts
# ============================================================

if "counts" in adata.layers:

    print("\n" + "=" * 80)
    print("Comparing X with counts")
    print("=" * 80)

    counts = adata.layers["counts"]

    if X.shape != counts.shape:
        print("[RESULT] X and counts have DIFFERENT shapes.")
    else:

        if sparse.issparse(X) and sparse.issparse(counts):

            difference = X != counts

            if difference.nnz == 0:
                print("[RESULT] X and counts are IDENTICAL.")
            else:
                print(
                    f"[RESULT] X and counts differ at "
                    f"{difference.nnz:,} entries."
                )

        elif not sparse.issparse(X) and not sparse.issparse(counts):

            identical = np.array_equal(X, counts)

            if identical:
                print("[RESULT] X and counts are IDENTICAL.")
            else:
                print("[RESULT] X and counts are DIFFERENT.")

        else:
            print(
                "[INFO] X and counts use different storage types "
                "(sparse vs dense), so direct comparison was skipped."
            )


# ============================================================
# Final summary
# ============================================================

print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(f"File exists: YES")
print(f"AnnData shape: {adata.shape}")
print(f"Available layers: {list(adata.layers.keys())}")

if "counts" in adata.layers:
    print("counts layer exists: YES")

    counts = adata.layers["counts"]

    if np.issubdtype(counts.dtype, np.integer):
        print("counts dtype is integer: YES")
    else:
        print("counts dtype is integer: NO")

    if sparse.issparse(counts):
        values = counts.data
    else:
        values = counts

    if values.size == 0:
        print("counts values are integer-valued: YES")
    else:
        integer_values = np.all(
            np.equal(values, np.floor(values))
        )
        print(f"counts values are integer-valued: {integer_values}")

else:
    print("counts layer exists: NO")

print("=" * 80)