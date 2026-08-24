import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


##############################################################################
# FILES
##############################################################################

PARQUET = "back_environment_cells.parquet"
H5AD = "front_microenvironment/xenium_with_microenvironment.h5ad"

OUTPUT_DIR = "pseudobulk_back_microenvironment_cluster"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


##############################################################################
# PARAMETERS
##############################################################################

DATASETS = [
    "GSM_atera_breast",
    "GSM_atera_cervix",
    "GSM_coad",
    "GSM_lung",
    "GSM_ov",
    "GSM_ovarian_ff",
    "zenodo17212542_prostate",
    "zenodo18000256_ovarian",
]


##############################################################################
# LOAD
##############################################################################

print("Loading parquet...")
front = pd.read_parquet(PARQUET)

print("Loading h5ad...")
adata = sc.read_h5ad(H5AD)

print("\nFront cells:", len(front))
print("H5AD cells:", adata.n_obs)
print("Genes:", adata.n_vars)


##############################################################################
# MATCH CELL IDS
##############################################################################

print("\nMatching cell IDs...")

obs_lookup = {
    u: i
    for i, u in enumerate(adata.obs_names)
}

front["obs_index"] = front["cell_uid"].map(obs_lookup)

n_before = len(front)

front = front[
    front["obs_index"].notna()
].copy()

front["obs_index"] = front["obs_index"].astype(int)

print(
    "Matched cells:",
    len(front),
    "/",
    n_before
)


##############################################################################
# KEEP ONLY ASSIGNED MICROENVIRONMENTS
##############################################################################

front = front[
    front["environment_microenvironment_cluster"].notna()
].copy()

print(
    "Cells with assigned microenvironment:",
    len(front)
)


##############################################################################
# FILTER DATASETS
##############################################################################

front = front[
    front["dataset"].isin(DATASETS)
].copy()

print(
    "Cells after dataset filtering:",
    len(front)
)


##############################################################################
# CHECK MICROENVIRONMENT CLUSTERS
##############################################################################

print("\nMicroenvironment clusters:")

print(
    front[
        "environment_microenvironment_cluster"
    ].value_counts(
        dropna=False
    ).sort_index()
)


##############################################################################
# CREATE DATASET-SPECIFIC ENVIRONMENT ID
##############################################################################

front["environment_id_unique"] = (
    front["dataset"].astype(str)
    + "*environment*"
    + front["environment_id"].astype(str)
)


##############################################################################
# RAW COUNTS
##############################################################################

X = adata.X
genes = adata.var_names

print("\nExpression matrix:")
print(type(X))

print(
    "Shape:",
    X.shape
)


##############################################################################
# PSEUDOBULK FUNCTION
##############################################################################

def build_pseudobulk(df):

    counts = []
    metadata = []

    ##########################################################################
    # GROUP BY ENVIRONMENT + MICROENVIRONMENT CLUSTER
    ##########################################################################

    grouped = df.groupby(
        [
            "environment_id_unique",
            "environment_microenvironment_cluster"
        ],
        sort=False
    )

    print(
        "\nNumber of pseudobulk groups:",
        grouped.ngroups
    )

    ##########################################################################
    # BUILD EACH PSEUDOBULK
    ##########################################################################

    for (
        env,
        microenvironment_cluster
    ), g in grouped:

        idx = g["obs_index"].values

        if len(idx) == 0:
            continue

        ######################################################################
        # GET EXPRESSION
        ######################################################################

        mat = X[idx]

        ######################################################################
        # SUM COUNTS
        ######################################################################

        if sparse.issparse(mat):

            summed = np.asarray(
                mat.sum(axis=0)
            ).ravel()

        else:

            summed = np.asarray(
                mat.sum(axis=0)
            ).ravel()

        ######################################################################
        # PSEUDOBULK ID
        ######################################################################

        pseudobulk_id = (
            f"environment_{env}"
            f"_microenvironment_{microenvironment_cluster}"
        )

        ######################################################################
        # STORE COUNTS
        ######################################################################

        counts.append(
            summed
        )

        ######################################################################
        # STORE METADATA
        ######################################################################

        metadata.append({

            "pseudobulk_id":
                pseudobulk_id,

            "environment_id":
                g["environment_id"].iloc[0],

            "environment_id_unique":
                env,

            "dataset":
                g["dataset"].iloc[0],

            "microenvironment_cluster":
                microenvironment_cluster,

            "environment_migration_cluster":
                g[
                    "environment_migration_cluster"
                ].iloc[0],

            "n_cells":
                len(g),

            "unique_cells":
                g["cell_uid"].nunique(),

            "total_raw_counts":
                int(summed.sum())
        })

    ##########################################################################
    # NO GROUPS
    ##########################################################################

    if len(counts) == 0:

        print(
            "No pseudobulk groups found."
        )

        return

    ##########################################################################
    # COUNTS MATRIX
    ##########################################################################

    counts = pd.DataFrame(
        np.column_stack(counts),
        index=genes,
        columns=[
            x["pseudobulk_id"]
            for x in metadata
        ]
    )

    ##########################################################################
    # METADATA
    ##########################################################################

    metadata = pd.DataFrame(
        metadata
    )

    ##########################################################################
    # SAVE COUNTS
    ##########################################################################

    counts_file = os.path.join(
        OUTPUT_DIR,
        "pseudobulk_microenvironment_counts.csv"
    )

    counts.to_csv(
        counts_file
    )

    ##########################################################################
    # SAVE METADATA
    ##########################################################################

    metadata_file = os.path.join(
        OUTPUT_DIR,
        "pseudobulk_microenvironment_metadata.csv"
    )

    metadata.to_csv(
        metadata_file,
        index=False
    )

    ##########################################################################
    # SUMMARY
    ##########################################################################

    print(
        "\nSaved counts:",
        counts_file
    )

    print(
        "Saved metadata:",
        metadata_file
    )

    print(
        "Number of pseudobulk samples:",
        len(metadata)
    )

    print(
        "Number of genes:",
        counts.shape[0]
    )

    print(
        "\nPseudobulk samples by microenvironment cluster:"
    )

    print(
        metadata[
            "microenvironment_cluster"
        ].value_counts(
            dropna=False
        ).sort_index()
    )

    print(
        "\nPseudobulk samples by dataset:"
    )

    print(
        metadata[
            "dataset"
        ].value_counts()
    )

    return counts, metadata


##############################################################################
# BUILD PSEUDOBULK
##############################################################################

counts, metadata = build_pseudobulk(
    front
)


##############################################################################
# FINISHED
##############################################################################

print("\n==========================================")
print("Finished.")
print("==========================================")

print(
    "\nOutput directory:",
    OUTPUT_DIR
)
