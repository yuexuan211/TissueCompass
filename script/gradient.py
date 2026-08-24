#!/usr/bin/env python3

import os
import re
import numpy as np
import pandas as pd

##############################################################################
# SETTINGS
##############################################################################

FRONT_COUNTS_FILE = (
    "pseudobulk_microenvironment_cluster/pseudobulk_microenvironment_counts.csv"
)

FRONT_METADATA_FILE = (
    "pseudobulk_microenvironment_cluster/pseudobulk_microenvironment_metadata.csv"
)

BACK_COUNTS_FILE = (
    "pseudobulk_back_microenvironment_cluster/pseudobulk_microenvironment_counts.csv"
)

BACK_METADATA_FILE = (
    "pseudobulk_back_microenvironment_cluster/pseudobulk_microenvironment_metadata.csv"
)

##############################################################################
# OUTPUT
##############################################################################

OUTPUT_DIR = "front_vs_back"

os.makedirs(OUTPUT_DIR, exist_ok=True)


##############################################################################
# SETTINGS
##############################################################################

PSEUDOCOUNT = 1.0

MIN_PAIRS = 2

CONSISTENCY_CUTOFF = 50.0


##############################################################################
# HELPER FUNCTION
##############################################################################


def find_column(df, target):

    matches = [col for col in df.columns if str(col).lower() == target.lower()]

    if len(matches) == 0:

        raise ValueError(
            f"\nERROR: Could not find column '{target}' in metadata.\n\n"
            f"Available columns:\n"
            f"{', '.join(map(str, df.columns))}"
        )

    return matches[0]


##############################################################################
# 1. READ COUNTS
##############################################################################

front_counts = pd.read_csv(FRONT_COUNTS_FILE, index_col=0)

back_counts = pd.read_csv(BACK_COUNTS_FILE, index_col=0)

##############################################################################
# 2. READ METADATA
##############################################################################

front_metadata = pd.read_csv(FRONT_METADATA_FILE)

back_metadata = pd.read_csv(BACK_METADATA_FILE)

##############################################################################
# 3. FIND pseudobulk_id COLUMN
##############################################################################

FRONT_ID_COL = find_column(front_metadata, "pseudobulk_id")

BACK_ID_COL = find_column(back_metadata, "pseudobulk_id")


##############################################################################
# 4. CLEAN pseudobulk_id
##############################################################################

front_metadata["pseudobulk_id"] = front_metadata[FRONT_ID_COL].astype(str).str.strip()

back_metadata["pseudobulk_id"] = back_metadata[BACK_ID_COL].astype(str).str.strip()


##############################################################################
# 5. CHECK pseudobulk_id
##############################################################################

if (
    front_metadata["pseudobulk_id"].isna() | (front_metadata["pseudobulk_id"] == "")
).any():

    raise ValueError("Front metadata contains missing/empty pseudobulk_id values.")


if (
    back_metadata["pseudobulk_id"].isna() | (back_metadata["pseudobulk_id"] == "")
).any():

    raise ValueError("Back metadata contains missing/empty pseudobulk_id values.")


##############################################################################
# 6. CHECK DUPLICATE pseudobulk_id
##############################################################################

front_dup = front_metadata.loc[
    front_metadata["pseudobulk_id"].duplicated(), "pseudobulk_id"
].unique()

back_dup = back_metadata.loc[
    back_metadata["pseudobulk_id"].duplicated(), "pseudobulk_id"
].unique()


if len(front_dup) > 0:

    raise ValueError(
        "\nDuplicate pseudobulk_id found in FRONT metadata:\n"
        + "\n".join(map(str, front_dup))
        + "\n\nEach pseudobulk_id must occur only once."
    )


if len(back_dup) > 0:

    raise ValueError(
        "\nDuplicate pseudobulk_id found in BACK metadata:\n"
        + "\n".join(map(str, back_dup))
        + "\n\nEach pseudobulk_id must occur only once."
    )


##############################################################################
# 7. GET COUNT SAMPLE IDS
##############################################################################

front_sample_ids = front_counts.columns.astype(str).tolist()

back_sample_ids = back_counts.columns.astype(str).tolist()


##############################################################################
# 8. CHECK COUNT SAMPLE IDS AGAINST METADATA
##############################################################################

front_metadata_ids = set(front_metadata["pseudobulk_id"])

back_metadata_ids = set(back_metadata["pseudobulk_id"])


front_missing_metadata = set(front_sample_ids) - front_metadata_ids

back_missing_metadata = set(back_sample_ids) - back_metadata_ids


if len(front_missing_metadata) > 0:

    print("\n[WARNING] Front count columns missing from metadata:")

    print(list(front_missing_metadata)[:20])

    raise ValueError(
        f"{len(front_missing_metadata)} Front count sample(s) "
        "are missing from metadata."
    )


if len(back_missing_metadata) > 0:

    print("\n[WARNING] Back count columns missing from metadata:")

    print(list(back_missing_metadata)[:20])

    raise ValueError(
        f"{len(back_missing_metadata)} Back count sample(s) "
        "are missing from metadata."
    )


##############################################################################
# 9. FIND COMMON pseudobulk IDs
##############################################################################

front_ids = front_metadata["pseudobulk_id"].tolist()

back_ids = back_metadata["pseudobulk_id"].tolist()


common_ids = [pid for pid in front_ids if pid in set(back_ids)]


front_only = [pid for pid in front_ids if pid not in set(back_ids)]


back_only = [pid for pid in back_ids if pid not in set(front_ids)]

##############################################################################
# 10. SAVE DROPPED IDs
##############################################################################

dropped_ids = pd.DataFrame(
    {
        "pseudobulk_id": (front_only + back_only),
        "present_in_front": ([True] * len(front_only) + [False] * len(back_only)),
        "present_in_back": ([False] * len(front_only) + [True] * len(back_only)),
    }
)


dropped_ids.to_csv(
    os.path.join(OUTPUT_DIR, "dropped_unpaired_pseudobulk_ids.csv"), index=False
)


##############################################################################
# 11. REQUIRE MINIMUM NUMBER OF PAIRS
##############################################################################

if len(common_ids) < MIN_PAIRS:

    raise ValueError(
        f"\nOnly {len(common_ids)} paired pseudobulk IDs were found.\n"
        f"At least {MIN_PAIRS} paired IDs are required."
    )


##############################################################################
# 12. GET COUNT-MATRIX COLUMN POSITIONS
##############################################################################

front_count_index = [front_sample_ids.index(pid) for pid in common_ids]

back_count_index = [back_sample_ids.index(pid) for pid in common_ids]


##############################################################################
# 13. CLEAN GENE IDs
##############################################################################

front_genes = front_counts.index.astype(str).str.strip()

back_genes = back_counts.index.astype(str).str.strip()


# Remove UTF-8 BOM
front_genes = front_genes.str.replace("^\ufeff", "", regex=True)

back_genes = back_genes.str.replace("^\ufeff", "", regex=True)


##############################################################################
# 14. FIND COMMON GENES
##############################################################################

front_gene_set = set(front_genes)
back_gene_set = set(back_genes)


common_genes = [
    gene
    for gene in front_genes
    if gene in back_gene_set and gene != "" and gene.lower() != "nan"
]


if len(common_genes) == 0:

    print("\nFirst 30 Front genes:")

    print(front_genes[:30].tolist())

    print("\nFirst 30 Back genes:")

    print(back_genes[:30].tolist())

    raise ValueError(
        "\nERROR: No common genes were found " "between Front and Back counts."
    )


##############################################################################
# 15. MATCH GENE ROWS
##############################################################################

front_gene_to_index = {gene: i for i, gene in enumerate(front_genes)}

back_gene_to_index = {gene: i for i, gene in enumerate(back_genes)}


front_gene_index = [front_gene_to_index[gene] for gene in common_genes]

back_gene_index = [back_gene_to_index[gene] for gene in common_genes]


##############################################################################
# 16. EXTRACT PAIRED COUNT MATRICES
##############################################################################

front_matrix = front_counts.iloc[front_gene_index, front_count_index].copy()


back_matrix = back_counts.iloc[back_gene_index, back_count_index].copy()


##############################################################################
# 17. CONVERT COUNTS TO NUMERIC
##############################################################################

front_matrix = front_matrix.apply(pd.to_numeric, errors="coerce").fillna(0)


back_matrix = back_matrix.apply(pd.to_numeric, errors="coerce").fillna(0)


##############################################################################
# 18. SET GENE NAMES
##############################################################################

front_matrix.index = common_genes
back_matrix.index = common_genes


##############################################################################
# 19. SET SAMPLE NAMES
##############################################################################

front_matrix.columns = [f"Front__{pid}" for pid in common_ids]

back_matrix.columns = [f"Back__{pid}" for pid in common_ids]


##############################################################################
# 20. COMBINE FRONT + BACK
##############################################################################

counts = pd.concat([front_matrix, back_matrix], axis=1)


##############################################################################
# 21. SAVE PAIRED COUNT MATRIX
##############################################################################

paired_counts_file = os.path.join(OUTPUT_DIR, "paired_front_back_counts.csv")

counts.to_csv(paired_counts_file)

##############################################################################
# 22. CREATE SAMPLE METADATA
##############################################################################

sample_metadata = pd.DataFrame(
    {
        "sample_id": list(front_matrix.columns) + list(back_matrix.columns),
        "pseudobulk_id": (common_ids + common_ids),
        "region": (["Front"] * len(common_ids) + ["Back"] * len(common_ids)),
    }
)


sample_metadata["region"] = pd.Categorical(
    sample_metadata["region"], categories=["Back", "Front"]
)


##############################################################################
# 23. SAVE PAIRED METADATA
##############################################################################

paired_metadata_file = os.path.join(OUTPUT_DIR, "paired_front_back_metadata.csv")

sample_metadata.to_csv(paired_metadata_file, index=False)


##############################################################################
# 24. VERIFY EXACT PAIRING
##############################################################################

front_pair_ids = (
    sample_metadata.loc[sample_metadata["region"] == "Front", "pseudobulk_id"]
    .astype(str)
    .tolist()
)


back_pair_ids = (
    sample_metadata.loc[sample_metadata["region"] == "Back", "pseudobulk_id"]
    .astype(str)
    .tolist()
)


if front_pair_ids != back_pair_ids:

    raise ValueError("ERROR: Front and Back pseudobulk pairing is not identical.")


##############################################################################
# 25. EXTRACT MICROENVIRONMENT GROUP
##############################################################################


def get_microenvironment_group(pseudobulk_id):

    match = re.search(r"(_microenvironment_\d+)$", str(pseudobulk_id))

    if match is None:

        return None

    return match.group(1).lstrip("_")


##############################################################################
# 26. GROUP PAIRED IDs BY MICROENVIRONMENT
##############################################################################

common_id_groups = {}


for pid in common_ids:

    group = get_microenvironment_group(pid)

    if group is None:

        print("[WARNING] Could not identify " "microenvironment group:", pid)

        continue

    if group not in common_id_groups:

        common_id_groups[group] = []

    common_id_groups[group].append(pid)


##############################################################################
# 27. SAVE GROUP MEMBERSHIP
##############################################################################

group_membership = []


for group in sorted(common_id_groups.keys()):

    for pid in common_id_groups[group]:

        group_membership.append(
            {
                "pseudobulk_id": pid,
                "microenvironment_group": group,
            }
        )


group_membership_df = pd.DataFrame(group_membership)


group_membership_file = os.path.join(
    OUTPUT_DIR, "microenvironment_group_membership.csv"
)


group_membership_df.to_csv(group_membership_file, index=False)

##############################################################################
# 28. CALCULATE GRADIENTS
##############################################################################

all_gradient_results = []

all_summary_results = []


for group in sorted(common_id_groups.keys()):

    ids = common_id_groups[group]

    ##########################################################################
    # PER-ID GRADIENT
    ##########################################################################

    gradient_list = []

    for pid in ids:

        front_sample = f"Front__{pid}"

        back_sample = f"Back__{pid}"

        ######################################################################
        # GET COUNTS
        ######################################################################

        front = pd.to_numeric(counts[front_sample], errors="coerce").fillna(0)

        back = pd.to_numeric(counts[back_sample], errors="coerce").fillna(0)

        ######################################################################
        # LOG2 GRADIENT
        ######################################################################

        gradient = np.log2((back + PSEUDOCOUNT) / (front + PSEUDOCOUNT))

        ######################################################################
        # CREATE RESULT
        ######################################################################

        tmp = pd.DataFrame(
            {
                "gene": counts.index.astype(str),
                "pseudobulk_id": pid,
                "microenvironment_group": group,
                "Front": front.values,
                "Back": back.values,
                "gradient_log2_Back_vs_Front": gradient.values,
            }
        )

        gradient_list.append(tmp)

    ##########################################################################
    # COMBINE IDS
    ##########################################################################

    group_gradient = pd.concat(gradient_list, ignore_index=True)

    ##########################################################################
    # ADD DIRECTION
    ##########################################################################

    group_gradient["direction"] = np.where(
        group_gradient["gradient_log2_Back_vs_Front"] < 0,
        "Decrease",
        np.where(
            group_gradient["gradient_log2_Back_vs_Front"] > 0, "Increase", "No_change"
        ),
    )

    ##########################################################################
    # SAVE PER-ID GRADIENT
    ##########################################################################

    group_gradient_file = os.path.join(OUTPUT_DIR, f"gradient_per_id_{group}.csv")

    group_gradient.to_csv(group_gradient_file, index=False)

    print("Saved:", group_gradient_file)

    all_gradient_results.append(group_gradient)

    ##########################################################################
    # SUMMARIZE GENES
    ##########################################################################

    summary = (
        group_gradient.groupby("gene")
        .agg(
            mean_gradient=("gradient_log2_Back_vs_Front", "mean"),
            median_gradient=("gradient_log2_Back_vs_Front", "median"),
            sd_gradient=("gradient_log2_Back_vs_Front", "std"),
            n_ids=("pseudobulk_id", "nunique"),
            n_decrease=("direction", lambda x: (x == "Decrease").sum()),
            n_increase=("direction", lambda x: (x == "Increase").sum()),
            n_no_change=("direction", lambda x: (x == "No_change").sum()),
        )
        .reset_index()
    )

    ##########################################################################
    # ADD GROUP
    ##########################################################################

    summary["microenvironment_group"] = group

    ##########################################################################
    # PERCENTAGES
    ##########################################################################

    summary["pct_decrease"] = summary["n_decrease"] / summary["n_ids"] * 100

    summary["pct_increase"] = summary["n_increase"] / summary["n_ids"] * 100

    ##########################################################################
    # DOMINANT DIRECTION
    ##########################################################################

    summary["dominant_direction"] = np.where(
        summary["pct_decrease"] > 50,
        "Decrease",
        np.where(summary["pct_increase"] > 50, "Increase", "Mixed"),
    )

    ##########################################################################
    # SORT
    ##########################################################################

    summary = summary.sort_values("mean_gradient", ascending=True)

    ##########################################################################
    # SAVE GROUP SUMMARY
    ##########################################################################

    summary_file = os.path.join(OUTPUT_DIR, f"gradient_summary_{group}.csv")

    summary.to_csv(summary_file, index=False)

    print("Saved:", summary_file)

    all_summary_results.append(summary)


##############################################################################
# 29. COMBINE ALL PER-ID RESULTS
##############################################################################

if len(all_gradient_results) > 0:

    all_gradients = pd.concat(all_gradient_results, ignore_index=True)

    all_gradient_file = os.path.join(
        OUTPUT_DIR, "gradient_per_id_ALL_microenvironments.csv"
    )

    all_gradients.to_csv(all_gradient_file, index=False)

    print("\nSaved:", all_gradient_file)


##############################################################################
# 30. COMBINE ALL SUMMARIES
##############################################################################

if len(all_summary_results) > 0:

    all_summaries = pd.concat(all_summary_results, ignore_index=True)

    all_summary_file = os.path.join(
        OUTPUT_DIR, "gradient_summary_ALL_microenvironments.csv"
    )

    all_summaries.to_csv(all_summary_file, index=False)

    print("Saved:", all_summary_file)


##############################################################################
# 31. FIND STRONGLY CONSISTENT DECREASES
##############################################################################

consistent_results = []


for group in sorted(all_summaries["microenvironment_group"].dropna().unique()):

    group_summary = all_summaries[
        all_summaries["microenvironment_group"] == group
    ].copy()

    ##########################################################################
    # >= 75% OF IDs DECREASE
    ##########################################################################

    consistent = group_summary[
        (group_summary["pct_decrease"] >= CONSISTENCY_CUTOFF)
        & (group_summary["mean_gradient"] < 0)
    ].copy()

    consistent = consistent.sort_values("mean_gradient", ascending=True)

    if len(consistent) > 0:

        consistent_results.append(consistent)

    ##########################################################################
    # SAVE GROUP
    ##########################################################################

    consistent_file = os.path.join(
        OUTPUT_DIR, f"genes_consistently_decreasing_{group}.csv"
    )

    consistent.to_csv(consistent_file, index=False)

    print("Saved:", consistent_file)


##############################################################################
# 32. MASTER CONSISTENT DECREASE FILE
##############################################################################

if len(consistent_results) > 0:

    consistent_all = pd.concat(consistent_results, ignore_index=True)

    consistent_all_file = os.path.join(
        OUTPUT_DIR, "genes_consistently_decreasing_ALL_microenvironments.csv"
    )

    consistent_all.to_csv(consistent_all_file, index=False)

    print("\nSaved:", consistent_all_file)


