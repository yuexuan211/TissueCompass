# DMICS

**Directional Migration Inference from Cytoplasmic Signatures (DMICS)** is a computational framework for inferring single-cell migration directions from spatial transcriptomics data by integrating cellular architecture, subcellular transcript localization, and circular statistical modeling.

## Overview

DMICS consists of three sequential computational components:

1. **Cellular Architecture Extractor:** Identifies individual cells from tissue images and reconstructs their spatial architecture.
2. **Subcellular Transcript Mapper:** Assigns spatially resolved transcripts to individual cells and characterizes their subcellular distributions.
3. **Migration Direction Predictor:** Analyzes subcellular transcript distributions using circular statistical modeling to infer the predominant migration direction of each cell.

The framework comprises nine sequential scripts organized into these three components.

## Installation

Clone the DMICS repository:

```bash
git clone https://github.com/<username>/DMICS.git
cd DMICS
```

DMICS uses two Conda environments for preprocessing and downstream analysis.

**1. Preprocessing environment**

```bash
conda env create -f preprocess.yml
conda activate preprocess
```

**2. DMICS environment**

```bash
conda env create -f DMICS.yml
conda activate DMICS
```

The environment names in the activation commands should match the `name:` fields in the corresponding YAML files.

## Workflow

The DMICS pipeline consists of nine scripts organized into three sequential components.

### Component 1. Cellular Architecture Extractor

This component processes tissue images, identifies individual cells, and reconstructs cellular spatial architecture.

| Step | Script | Description |
|---|---|---|
| 01 | `001_tile_image.py` | Tile tissue images |
| 02 | `002_seg.py` | Perform image segmentation |
| 03 | `003_extract_boundary.py` | Extract cell boundaries |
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

This component maps spatially resolved transcripts to individual cells and identifies cytoplasmic transcripts associated with the cellular leading edge.

| Step | Script | Description |
|---|---|---|
| 05 | `005_assign_transcript.py` | Assign transcripts to individual cells |
| 06 | `006_merge_transcript.py` | Merge transcript information |
| 07 | `007_filter_leading_edge.py` | Filter leading edge-associated transcripts |
| 08 | `008_select_cyto_transcript.py` | Select cytoplasmic transcripts |

Activate the DMICS environment:

```bash
conda activate DMICS
```

Execute the scripts sequentially:

```bash
python scripts/005_assign_transcript.py
python scripts/006_merge_transcript.py
python scripts/007_filter_leading_edge.py
python scripts/008_select_cyto_transcript.py
```

### Component 3. Migration Direction Predictor

This component analyzes the spatial distribution of cytoplasmic transcripts using circular statistical modeling to infer cell migration directions.

| Step | Script | Description |
|---|---|---|
| 09 | `009_direction.py` | Infer single-cell migration directions |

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
| 007_filter_leading_edge.py           |
| 008_select_cyto_transcript.py        |
+--------------------------------------+
            |
            v
+--------------------------------------+
| 3. Migration Direction Predictor     |
|                                      |
| 009_direction.py                     |
+--------------------------------------+
            |
            v
  Single-cell Migration Directions
```

## Repository Structure

```text
DMICS/
├── scripts/
│   ├── 001_tile_image.py
│   ├── 002_seg.py
│   ├── 003_extract_boundary.py
│   ├── 004_stitch_image.py
│   ├── 005_assign_transcript.py
│   ├── 006_merge_transcript.py
│   ├── 007_filter_leading_edge.py
│   ├── 008_select_cyto_transcript.py
│   └── 009_direction.py
├── preprocess.yml
├── DMICS.yml
└── README.md
```

## Input Data

DMICS is designed to analyze spatial transcriptomics datasets containing:

- Tissue images for cellular architecture reconstruction
- Spatially resolved transcript coordinates and gene identities
- Cell and nuclear segmentation information, where applicable

## Output

DMICS generates inferred migration directions at single-cell resolution based on subcellular transcript distributions.

The predicted directions can be used to investigate spatial patterns of cell migration and their relationships with the surrounding tissue microenvironment.

**Note:** DMICS provides computationally inferred migration directions rather than direct measurements of cell movement.

## Citation

If you use DMICS in your research, please cite the corresponding publication.

*Citation information will be updated upon publication.*

## Contact

For questions, bug reports, or feature requests, please open an issue in this GitHub repository.