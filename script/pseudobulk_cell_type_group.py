import os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


##############################################################################
# FILES
##############################################################################

PARQUET = "front_environment_cells.parquet"
H5AD = "front_microenvironment/xenium_with_microenvironment.h5ad"

OUTPUT_DIR = "pseudobulk_celltype_group"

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

CELL_TYPES = [
    "T",
    "Macrophage",
    "CAF",
    "Tumor",
]


##############################################################################
# LOAD
##############################################################################

front = pd.read_parquet(
    PARQUET
)

adata = sc.read_h5ad(
    H5AD
)

print(
    "Loaded H5AD:",
    adata.shape
)

print(
    "Available layers:",
    list(adata.layers.keys())
)


##############################################################################
# CHECK COUNTS LAYER
##############################################################################

if "counts" not in adata.layers:

    raise ValueError(
        'adata.layers["counts"] does not exist. '
        "Available layers: "
        f"{list(adata.layers.keys())}"
    )

counts_layer = adata.layers["counts"]

print(
    'Using adata.layers["counts"] as the raw count matrix.'
)

print(
    "Counts layer type:",
    type(counts_layer)
)

print(
    "Counts layer shape:",
    counts_layer.shape
)

print(
    "Counts layer dtype:",
    counts_layer.dtype
)

if counts_layer.shape != adata.shape:

    raise ValueError(
        'adata.layers["counts"] shape does not match '
        f"adata.shape: {counts_layer.shape} vs {adata.shape}"
    )


##############################################################################
# MATCH CELL IDS
##############################################################################

obs_lookup = {
    u: i
    for i, u in enumerate(adata.obs_names)
}

front["obs_index"] = front[
    "cell_uid"
].map(
    obs_lookup
)

front = front[
    front["obs_index"].notna()
].copy()

front["obs_index"] = front[
    "obs_index"
].astype(int)

print(
    "Cells matched to H5AD:",
    len(front)
)


##############################################################################
# KEEP ONLY ASSIGNED MICROENVIRONMENTS
##############################################################################

front = front[
    front[
        "environment_microenvironment_cluster"
    ].notna()
].copy()

print(
    "Cells after microenvironment filtering:",
    len(front)
)


##############################################################################
# FILTER DATASETS + CELL TYPES
##############################################################################

front = front[
    front["dataset"].isin(DATASETS)
    &
    front["cell_type_group"].isin(CELL_TYPES)
].copy()

print(
    "Cells after dataset/cell-type filtering:",
    len(front)
)


##############################################################################
# CREATE DATASET-SPECIFIC ENVIRONMENT ID
##############################################################################

front["environment_id_unique"] = (
    front["dataset"].astype(str)
    + "_environment_"
    + front["environment_id"].astype(str)
)


##############################################################################
# RAW COUNTS
##############################################################################

# IMPORTANT:
# Use the raw counts layer rather than adata.X.

X = adata.layers["counts"]

genes = adata.var_names

print(
    'Pseudobulk input = adata.layers["counts"]'
)

print(
    "Input matrix:",
    type(X),
    X.shape
)


##############################################################################
# CHECK COUNTS ARE INTEGER-LIKE
##############################################################################

if sparse.issparse(X):

    sample_values = X.data

else:

    sample_values = np.asarray(X).ravel()


if len(sample_values) > 0:

    if not np.allclose(
        sample_values,
        np.round(sample_values)
    ):

        raise ValueError(
            'adata.layers["counts"] contains '
            "non-integer values. Expected raw counts."
        )


##############################################################################
# PSEUDOBULK FUNCTION
##############################################################################

def build_pseudobulk(
    df,
    celltype
):

    counts = []

    metadata = []


    ##########################################################################
    # GROUP BY ENVIRONMENT
    ##########################################################################

    for (
        env,
        g
    ) in df.groupby(
        "environment_id_unique",
        sort=False
    ):

        idx = g[
            "obs_index"
        ].values


        if len(idx) == 0:

            continue


        ######################################################################
        # COUNTS FROM adata.layers["counts"]
        ######################################################################

        mat = X[
            idx
        ]


        if sparse.issparse(mat):

            summed = np.asarray(
                mat.sum(
                    axis=0
                )
            ).ravel()

        else:

            summed = np.asarray(
                mat.sum(
                    axis=0
                )
            ).ravel()


        ######################################################################
        # PSEUDOBULK ID
        ######################################################################

        pseudobulk_id = (
            f"{celltype}_environment_{env}"
        )


        ######################################################################
        # SAVE COUNTS
        ######################################################################

        counts.append(
            summed
        )


        ######################################################################
        # SAVE METADATA
        ######################################################################

        metadata.append(
            {
                "pseudobulk_id":
                    pseudobulk_id,

                "environment_id":
                    g[
                        "environment_id"
                    ].iloc[0],

                "environment_id_unique":
                    env,

                "dataset":
                    g[
                        "dataset"
                    ].iloc[0],

                "cell_type_group":
                    celltype,

                "environment_migration_cluster":
                    g[
                        "environment_migration_cluster"
                    ].iloc[0],

                "microenvironment_cluster":
                    g[
                        "environment_microenvironment_cluster"
                    ].iloc[0],

                "migration_cluster_n_cells":
                    len(g),

                "unique_cells":
                    g[
                        "cell_uid"
                    ].nunique(),

                "total_raw_counts":
                    int(
                        summed.sum()
                    ),
            }
        )


    ##########################################################################
    # CHECK
    ##########################################################################

    if len(counts) == 0:

        print(
            f"{celltype}: no environments"
        )

        return


    ##########################################################################
    # CREATE COUNTS MATRIX
    ##########################################################################

    counts = pd.DataFrame(
        np.column_stack(
            counts
        ),
        index=genes,
        columns=[
            x[
                "pseudobulk_id"
            ]
            for x in metadata
        ]
    )


    ##########################################################################
    # CREATE METADATA
    ##########################################################################

    metadata = pd.DataFrame(
        metadata
    )


    ##########################################################################
    # VERIFY
    ##########################################################################

    assert (
        counts.shape[1]
        ==
        metadata.shape[0]
    )

    assert np.all(
        counts.columns
        ==
        metadata[
            "pseudobulk_id"
        ].values
    )


    ##########################################################################
    # SAVE
    ##########################################################################

    counts_file = os.path.join(
        OUTPUT_DIR,
        f"pseudobulk_{celltype}_counts.csv"
    )

    metadata_file = os.path.join(
        OUTPUT_DIR,
        f"pseudobulk_{celltype}_metadata.csv"
    )


    counts.to_csv(
        counts_file
    )

    metadata.to_csv(
        metadata_file,
        index=False
    )


    ##########################################################################
    # SUMMARY
    ##########################################################################

    print()
    print(
        f"Cell type: {celltype}"
    )

    print(
        "  Environments:",
        metadata.shape[0]
    )

    print(
        "  Cells:",
        metadata[
            "unique_cells"
        ].sum()
    )

    print(
        "  Total raw counts:",
        metadata[
            "total_raw_counts"
        ].sum()
    )

    print(
        "  Counts shape:",
        counts.shape
    )

    print(
        "  Counts:",
        counts_file
    )

    print(
        "  Metadata:",
        metadata_file
    )


##############################################################################
# BUILD FOR EACH CELL TYPE
##############################################################################

cell_types = (
    front[
        "cell_type_group"
    ]
    .dropna()
    .sort_values()
    .unique()
)

print()
print(
    "Cell types found:",
    list(cell_types)
)


for celltype in cell_types:

    df = front[
        front[
            "cell_type_group"
        ]
        ==
        celltype
    ].copy()

    build_pseudobulk(
        df,
        celltype
    )

