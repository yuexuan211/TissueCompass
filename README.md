# TissueCompass

**TissueCompass** is a computational framework for inferring single-cell directional dynamics from tissue datasets by integrating cellular architecture, subcellular transcript localization, and circular statistical modeling.

## Overview

TissueCompass consists of three sequential computational components:

1. **Cellular Architecture Extractor:** Identifies individual cells from tissue images and reconstructs their spatial architecture.
2. **Subcellular Transcript Mapper:** Assigns spatially resolved transcripts to individual cells and characterizes their subcellular distributions.
3. **Directional Dynamics Predictor:** Analyzes subcellular transcript distributions using circular statistical modeling to infer the predominant direction of each cell.

The framework comprises nine sequential scripts organized into these three components.

## Installation

Clone the TissueCompass repository:

```bash
git clone https://github.com/yuexuan211/TissueCompass.git
cd TissueCompass
```

TissueCompass uses two Conda environments for preprocessing and downstream analysis.

**1. Preprocessing environment**

```bash
conda env create -f preprocess.yml
conda activate preprocess
```

**2. TissueCompass environment**

```bash
conda env create -f TissueCompass.yml
conda activate TissueCompass
```

The environment names in the activation commands should match the `name:` fields in the corresponding YAML files.

## High-Performance Computing (HPC)

TissueCompass implements an **automated, dependency-aware HPC pipeline** using the Load Sharing Facility (LSF) job scheduler, enabling scalable and parallel analysis of multiple spatial transcriptomics datasets.

The pipeline employs a manifest-based job array strategy to distribute computational tasks across datasets while maintaining strict dependencies between sequential processing stages.

### Automated Pipeline Execution

The workflow consists of nine sequential processing stages organized into three major components:

| Component | Scripts | Description |
|---|---|---|
| Cellular Architecture Extractor | `001`–`004` | Image processing, segmentation, and cellular architecture reconstruction |
| Subcellular Transcript Mapper | `005`–`008` | Transcript assignment and subcellular transcript characterization |
| Directional Dynamics Predictor | `009` | Single-cell directional dynamics inference |

**Dependency-aware execution:** Each processing stage is dependent on the successful completion of all required jobs from the preceding stage. Downstream stages are prevented from executing if any required upstream job fails, ensuring data integrity and preventing propagation of incomplete intermediate results.

### Parallel Processing

TissueCompass supports simultaneous processing of multiple datasets through LSF job arrays.

A tab-separated manifest file specifies the input datasets:

```text
sample_id	path
sample_01	/path/to/sample_01
sample_02	/path/to/sample_02
sample_03	/path/to/sample_03
```

Each dataset can be distributed across multiple array tasks, allowing computational workloads to be processed in parallel.

The number of tasks per dataset is controlled by the `--n_jobs` parameter (default: 50).

### LSF Job Management

The `lsf/` directory contains three shell scripts:

| Script | Description |
|---|---|
| `submit_pipeline.sh` | Orchestrates pipeline submission and manages dependencies between stages |
| `run_array.sh` | Supports execution of LSF job arrays |
| `run_job.sh` | Executes individual computational tasks in the corresponding Conda environment |

### Execution Strategy

The pipeline combines two execution strategies:

- **Within-stage parallelization:** Multiple datasets and computational tasks are processed concurrently using LSF job arrays.
- **Between-stage synchronization:** Each downstream stage begins only after all required tasks in the preceding stage have completed successfully.

This design enables efficient resource utilization while ensuring reliable execution of the complete analysis workflow.

### Computing Environments

Two Conda environments are used:

- `preprocess.yml`: Scripts `001`–`002`
- `TissueCompass.yml`: Scripts `003`–`009`

The LSF execution scripts automatically select the appropriate environment for each processing stage. The number of parallel tasks, memory requirements, and computational resources should be adjusted according to dataset size and the available HPC infrastructure.

**Note:** TissueCompass is designed for LSF-based HPC execution. Users working with other schedulers, such as SLURM, may adapt the job submission scripts to their local computing environment.

## Workflow

The TissueCompass pipeline consists of nine scripts organized into three sequential components.

### Component 1. Cellular Architecture Extractor

This component processes tissue images, identifies individual cells, and reconstructs cellular spatial architecture.

| Step | Script | Description |
|---|---|---|
| 01 | `001_tile_image.py` | Tile tissue immunofluorescence (IF) images |
| 02 | `002_seg.py` | Perform whole-cell segmentation using both membrane channel and nucleus channel |
| 03 | `003_extract_boundary.py` | Extract cell morphological features |
| 04 | `004_stitch_image.py` | Stitch image tiles and segmentation results |

Activate the preprocessing environment:

```bash
conda activate preprocess
```

Execute the scripts sequentially:

```bash
python scripts/001_tile_image.py
python scripts/002_seg.py
python scripts/003_extract_boundary.py
python scripts/004_stitch_image.py
```

### Component 2. Subcellular Transcript Mapper

This component maps spatially resolved transcripts to individual cells and identifies cytoplasmic transcripts that encode directional signal.

| Step | Script | Description |
|---|---|---|
| 05 | `005_assign_transcript.py` | Assign transcripts to individual cells |
| 06 | `006_merge_transcript.py` | Merge transcript information across the dataset|
| 07 | `007_filter_leading_edge.py` | Filter for direction-associated transcripts |
| 08 | `008_select_cyto_transcript.py` | Select cytoplasmic transcripts |

Activate the TissueCompass environment:

```bash
conda activate TissueCompass
```

Execute the scripts sequentially:

```bash
python scripts/005_assign_transcript.py
python scripts/006_merge_transcript.py
python scripts/007_filter_directional_signal.py
python scripts/008_select_cyto_transcript.py
```

### Component 3. Directional Dynamics Predictor

This component analyzes the spatial distribution of cytoplasmic transcripts using circular statistical modeling to infer cell directional dynamics.

| Step | Script | Description |
|---|---|---|
| 09 | `009_direction.py` | Infer single-cell directional dynamics |

Execute the final script:

```bash
python scripts/009_direction.py
```

## Pipeline Summary

```text
Spatial Transcriptomics Data
            |
            v
+--------------------------------------+
| 1. Cellular Architecture Extractor   |
|                                      |
| 001_tile_image.py                    |
| 002_seg.py                           |
| 003_extract_boundary.py              |
| 004_stitch_image.py                  |
+--------------------------------------+
            |
            v
+--------------------------------------+
| 2. Subcellular Transcript Mapper     |
|                                      |
| 005_assign_transcript.py             |
| 006_merge_transcript.py              |
| 007_filter_directional_signal.py           |
| 008_select_cyto_transcript.py        |
+--------------------------------------+
            |
            v
+--------------------------------------+
| 3. Directional Dynamics Predictor     |
|                                      |
| 009_direction.py                     |
+--------------------------------------+
            |
            v
  Single-cell Directional Dynamics
```

## Repository Structure

```text
TissueCompass/
├── scripts/
│   ├── 001_tile_image.py
│   ├── 002_seg.py
│   ├── 003_extract_boundary.py
│   ├── 004_stitch_image.py
│   ├── 005_assign_transcript.py
│   ├── 006_merge_transcript.py
│   ├── 007_filter_directional_signal.py
│   ├── 008_select_cyto_transcript.py
│   └── 009_direction.py
├── preprocess.yml
├── TissueCompass.yml
└── README.md
```

## Input Data

TissueCompass is designed to analyze spatial transcriptomics datasets containing:

- IF images: Images containing cell membrane and nuclear staining channels for reconstructing cellular architecture.
For 10x Genomics Xenium, the required images are located in the morphology_focus/ directory:
ch0000_dapi.ome.tif: DAPI nuclear staining.
ch0001_atp1a1_e-cadherin_cd45.ome.tif: ATP1A1/E-Cadherin/CD45 membrane-associated staining.

- Spatial transcript data: Transcript-level information containing spatial coordinates and gene identities.
For Xenium, this information is provided in transcripts.parquet.

## Output

TissueCompass infers cell directional dynamics at single-cell resolution. The output includes the following information for each cell:

- Cell ID: Unique cell identifier within the whole tissue image.
- Transcript coordinates: Spatial locations of transcripts associated with each cell.
- Inferred directional dynamics: Dominant direction, reported in both radians and degrees.
- Directional enrichment score: Quantitative measure of transcript directional enrichment.
- Weighted Rayleigh test p-value: Statistical significance of directional transcript enrichment.
- Directional dynamics classification: Classification of cells as directionally biased or directionally unbiased based on directional enrichment.
- Transcript count: Total number of cytoplasmic direction-associated transcripts assigned to each cell.

## Citation

If you use TissueCompass in your research, please cite the corresponding publication.

*Citation information will be updated upon publication.*

## Contact

For questions, bug reports, or feature requests, please open an issue in this GitHub repository.