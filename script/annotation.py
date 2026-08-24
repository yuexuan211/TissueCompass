##############################################################################
# IMPORTS
##############################################################################

import scanpy as sc

##############################################################################
# INPUT
##############################################################################

H5AD = "xenium_output/combined_xenium_clustered.h5ad"

adata = sc.read_h5ad(H5AD)

##############################################################################
# LEIDEN -> CELL TYPE MAPPING
##############################################################################

cell_type_map = {
    "0": "tumor",
    "1": "tumor",
    "2": "tumor",
    "3": "tumor",
    "4": "tumor",
    "5": "caf_cxcl12",
    "6": "endothelial",
    "7": "macrophage_ifn",
    "8": "macrophage_resident",
    "9": "caf_pdgfra",
    "10": "tumor",
    "11": "tumor",
    "12": "tnk",
    "13": "tumor",
    "14": "tumor",
    "15": "tumor",
    "16": "cd8t",
    "17": "tumor",
    "18": "tumor",
    "19": "caf_mycaf",
    "20": "caf",
    "21": "tumor",
    "22": "tumor",
    "23": "caf",
    "24": "plasma",
    "25": "tumor",
    "26": "tumor",
    "27": "tumor",
    "28": "tumor",
}

##############################################################################
# LEIDEN -> CELL TYPE CLEAN MAPPING
##############################################################################
cell_type_clean_map = {
    "0": "tumor",
    "1": "tumor",
    "2": "tumor",
    "3": "tumor",
    "4": "tumor",
    "5": "fibroblast",
    "6": "endothelial",
    "7": "macrophage",
    "8": "macrophage",
    "9": "fibroblast",
    "10": "tumor",
    "11": "tumor",
    "12": "t",
    "13": "tumor",
    "14": "tumor",
    "15": "tumor",
    "16": "t",
    "17": "tumor",
    "18": "tumor",
    "19": "fibroblast",
    "20": "fibroblast",
    "21": "tumor",
    "22": "tumor",
    "23": "fibroblast",
    "24": "b",
    "25": "tumor",
    "26": "tumor",
    "27": "tumor",
    "28": "tumor",
}
##############################################################################
# ADD CELL TYPE COLUMN
##############################################################################

adata.obs["cell_type"] = (
    adata.obs["leiden"]
    .astype(str)
    .map(cell_type_map)
    .fillna("Unknown")
)

adata.obs["cell_type_clean"] = (
    adata.obs["leiden"]
    .astype(str)
    .map(cell_type_clean_map)
    .fillna("Unknown")
)


##############################################################################
# OPTIONAL: MAKE CATEGORICAL
##############################################################################

adata.obs["cell_type"] = (
    adata.obs["cell_type"]
    .astype("category")
)

adata.obs["cell_type_clean"] = (
    adata.obs["cell_type_clean"]
    .astype("category")
)
##############################################################################
# SAVE
##############################################################################

adata.write_h5ad(H5AD)

print(adata.obs["cell_type"].value_counts())
print(adata.obs["cell_type_clean"].value_counts())