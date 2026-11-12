# TissueCompass

**TissueCompass** is a computational framework for inferring single-cell directional dynamics from tissue datasets by integrating cellular architecture, subcellular transcript localization, and circular statistical modeling.

![TissueCompass workflow](images/TissueCompass.png)

## Overview

TissueCompass consists of three sequential computational components:

1. **Cellular Architecture Extractor:** Segments cells and nuclei and reconstructs their spatial architecture.
2. **Subcellular Transcript Mapper:** Assigns spatially resolved transcripts to cells and identifies cytoplasmic transcripts from a selected gene list.
3. **Directional Dynamics Predictor:** Uses circular statistical modeling to infer directional bias from subcellular transcript distributions.

The workflow contains nine scripts, executed sequentially to process one sample.

## Installation

Clone the repository:

```bash
git clone https://github.com/yuexuan211/TissueCompass.git
cd TissueCompass
```

Create the two Conda environments:

```bash
conda env create -f preprocess.yml
conda env create -f TissueCompass.yml
```

The commands below assume the YAML environment names are `preprocess` and `TissueCompass`. If their `name:` fields differ, use those names when activating the environments.

| Environment | Steps |
|---|---|
| `preprocess` | 001–002 |
| `TissueCompass` | 003–009 |

Step 002 additionally requires a local Mesmer TensorFlow SavedModel directory compatible with the installed TensorFlow/DeepCell environment. Supply this directory through `--model_path`; the script does not download the model.

## Prepare the inputs

Place the following inputs directly inside one sample directory:

| Input | Required filename or format |
|---|---|
| DAPI image | One filename containing `morphology_focus_0000` and ending in `ome.tif`, for example `morphology_focus_0000.ome.tif` |
| Membrane image | One filename containing `morphology_focus_0001` and ending in `ome.tif`, for example `morphology_focus_0001.ome.tif` |
| Transcript table | `<sample_id>_transcripts.parquet`, containing `x_location`, `y_location`, and `feature_name` |
| Direction-associated gene list | A text file with one gene name per line, supplied through `--gene_file` |

The image search is not recursive. If your Xenium export uses different image names or stores images in a `morphology_focus/` subdirectory, copy or link the appropriate channels into the sample directory using the names above. The image reader uses the first TIFF page and expects a 2D image for each channel.

**The sample ID must match the sample directory name**. For example, directory `/data/sample_01` should contain `sample_01_transcripts.parquet`. Step 005 uses `--sample_id`, while step 007 derives the transcript filename from the directory name. Copy or rename a source `transcripts.parquet` accordingly.

Transcript coordinates must be in micrometers and aligned with the image coordinates. The workflow uses **0.2125 µm/pixel**. Steps 005 and 008 expose `--pixel_size`; step 002 currently sets `image_mpp=0.2125` inside the script. If your image resolution differs, update that setting and use the matching pixel size in both transcript-processing steps.

## Configure the sample

Run the following commands from the repository root in a Bash-compatible terminal. Replace the example paths with your actual paths and keep the same terminal session for subsequent steps.

```bash
DATASET_PATH="/path/to/sample_01"
SAMPLE_ID="sample_01"
MODEL_PATH="/path/to/Mesmer_saved_model"
GENE_FILE="/path/to/direction_dynamics_associated_transcripts.txt"
PIXEL_SIZE="0.2125"
```

## Component 1: Cellular Architecture Extractor

### Step 001: Generate overlapping image tiles

Activate the preprocessing environment and generate paired DAPI and enhanced membrane tiles:

```bash
conda activate preprocess

python scripts/001_tile_image.py \
    --dataset_path "$DATASET_PATH" \
    --crop_size 1024 1024 \
    --overlap 100
```

Outputs inside the sample directory:

- `boost_dapi_tile/`: DAPI tiles saved as float32.
- `boost_membrane_tile/`: Enhanced membrane tiles saved as float32.

The default tiles are 1024 × 1024 pixels with a nominal overlap of 100 pixels. Edge tiles are positioned to cover the image boundary and can have larger overlaps. Only the membrane channel is enhanced.

### Step 002: Segment cells and nuclei

Run Mesmer on each paired tile using the local model:

```bash
python scripts/002_seg.py \
    --dataset_path "$DATASET_PATH" \
    --model_path "$MODEL_PATH"
```

Segmentation runs on the CPU. Outputs are saved in `mesmer_results/`:

- `*_cells.tif` and `*_nuclei.tif`: Segmentation masks.
- `*_cells.parquet` and `*_nuclei.parquet`: Morphological features and tile-local centroids.

Tiles are skipped if either image channel has a maximum intensity of zero or if either segmentation contains no labeled objects. A tile with all four output files already present is also skipped.

### Step 003: Extract cell and nuclear boundaries

Switch to the TissueCompass environment:

```bash
conda activate TissueCompass

python scripts/003_extract_boundary.py \
    --dataset_path "$DATASET_PATH"
```

This step extracts the longest contour for each labeled object and saves the following files in `mesmer_results/`:

- `*_cell_boundaries.parquet`
- `*_nucleus_boundaries.parquet`

Boundary coordinates are tile-local `(x, y)` pixel coordinates. Morphological features were already calculated in step 002.

### Step 004: Combine tiles in global image coordinates

```bash
python scripts/004_stitch_image.py \
    --dataset_path "$DATASET_PATH" \
    --tile_size 1024 \
    --overlap 100
```

Use the same tile size and overlap as step 001. This stitching script assumes square tiles.

This step adds tile offsets to centroids and boundaries and retains objects whose local centroids are more than `overlap // 2` pixels from each tile edge. It saves:

- `stitched_cells.parquet`
- `stitched_nuclei.parquet`

This is a centroid-margin filter, not geometric duplicate removal. Larger overlaps at image edges can retain duplicate objects, and the outer image margin is also excluded.

## Component 2: Subcellular Transcript Mapper

Keep the `TissueCompass` environment active for steps 005–009.

### Step 005: Assign transcripts to cells

```bash
python scripts/005_assign_transcript.py \
    --dataset_path "$DATASET_PATH" \
    --sample_id "$SAMPLE_ID" \
    --pixel_size "$PIXEL_SIZE" \
    --tile_size 1000 \
    --chunk_size 1000000 \
    --out_dir_name tile_counts
```

Inputs are `stitched_cells.parquet` and `${SAMPLE_ID}_transcripts.parquet`.

This step converts transcript coordinates from micrometers to pixels, assigns transcripts to intersecting cell polygons, and counts transcripts per cell and gene. If a transcript intersects multiple cells, the nearest stored cell centroid determines its assignment.

Outputs are `tile_counts/tile_*.parquet`, with columns `cell_uid`, `gene`, and `count`.

Here, `--tile_size 1000` defines computational regions for transcript assignment; it does not need to match the image tile size. `--chunk_size` controls the number of transcript rows read per batch. The current implementation rereads the transcript table for each computational region.

Keep `--out_dir_name tile_counts` when using step 006 as provided.

### Step 006: Build the cell-by-gene count matrix

```bash
python scripts/006_merge_transcript.py \
    --dataset_path "$DATASET_PATH"
```

This step combines `tile_counts/tile_*.parquet`, sums repeated cell–gene pairs, and saves `adata.h5ad`:

- `adata.X`: Sparse raw transcript counts.
- `adata.obs_names`: Cell UIDs.
- `adata.var_names`: Gene names.

Cells without assigned counts are not added to the matrix. This step does not normalize counts or add spatial metadata.

### Step 007: Filter direction-associated transcripts

```bash
python scripts/007_filter_directional_signal.py \
    --dataset_path "$DATASET_PATH" \
    --gene_file "$GENE_FILE"
```

This step reads `<sample_directory_name>_transcripts.parquet` and retains genes listed in the supplied text file. Gene names are stripped of surrounding whitespace and converted to uppercase for matching; retained gene names are also written in uppercase.

Output: `filtered_transcripts.parquet`.

### Step 008: Select cytoplasmic transcripts

```bash
python scripts/008_select_cyto_transcript.py \
    --dataset_path "$DATASET_PATH" \
    --pixel_size "$PIXEL_SIZE"
```

Inputs:

- `stitched_cells.parquet`
- `stitched_nuclei.parquet`
- `filtered_transcripts.parquet`

This step retains transcripts strictly inside a cell polygon and outside all nuclear polygons, then attaches the available cell metadata.

Output: `math.parquet`. Its `x_location` and `y_location` columns are in **pixels**, as are the cell centroids and boundaries used in step 009.

This step uses the first matching cell when multiple cell polygons contain a transcript; it does not use the nearest-centroid rule from step 005. Points exactly on polygon boundaries do not satisfy the `within` predicate.

## Component 3: Directional Dynamics Predictor

### Step 009: Infer single-cell directional dynamics

```bash
python scripts/009_direction.py \
    --dataset_path "$DATASET_PATH"
```

Input: `math.parquet`.

Output: `cell_directions_update.parquet`.

The script weights each transcript using its normalized radial distance from the cell centroid to the cell boundary, with exponent `alpha=2`. It calculates the weighted mean direction, mean resultant length, and weighted Rayleigh p-value using the supplied statistical implementation.

Cells require at least five selected cytoplasmic transcripts, a valid boundary with at least ten coordinate points, and at least two positive transcript weights. Cells failing these checks are omitted from the output.

| Column | Description |
|---|---|
| `cell_uid` | Cell identifier |
| `direction_rad` | Inferred direction in radians |
| `direction_deg` | Inferred direction in degrees |
| `R_bar` | Weighted mean resultant length |
| `score` | Same value as `R_bar` |
| `Z` | Weighted Rayleigh statistic |
| `p_value` | Weighted Rayleigh p-value from the supplied implementation |
| `directionally_biased` | `True` when `p_value < 0.05` and `R_bar > 0.5` |
| `n_transcripts` | Number of selected cytoplasmic transcripts for the cell |

Directions use the image coordinate system: positive x points right, and positive y follows the image y-axis, typically downward. P-values are not adjusted for multiple testing. Inferred directional bias is not a direct measurement of cell movement.

## Rerunning the workflow

The scripts have different existing-output behaviors:

| Step | Existing-output behavior |
|---|---|
| 001 | Rewrites generated tile files |
| 002 | Skips a tile when all four segmentation and feature outputs exist |
| 003 | Skips a tile when both boundary outputs exist |
| 004 | Skips when both stitched outputs exist |
| 005 | Skips existing per-region count files |
| 006 | Skips when `adata.h5ad` exists |
| 007–008 | Rewrites the corresponding output |
| 009 | Skips when `cell_directions_update.parquet` exists |

When changing inputs or parameters, use a fresh sample working directory or remove the affected intermediate outputs before rerunning dependent steps. Existing output files are not checked for parameter compatibility. Stop and resolve any error before continuing to the next command.

## Citation

If you use TissueCompass in your research, please cite the corresponding publication.

*Citation information will be updated upon publication.*

## Contact

For questions, bug reports, or feature requests, please open an issue in this GitHub repository.
