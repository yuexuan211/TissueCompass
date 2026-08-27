#!/usr/bin/env python

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import re
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
from skimage.measure import regionprops
from deepcell.applications import Application
from deepcell_toolbox.deep_watershed import deep_watershed
from deepcell_toolbox.processing import histogram_normalization, percentile_threshold

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
warnings.filterwarnings("default")

# =========================================================
# MESMER OUTPUT FORMAT
# =========================================================
def format_output_mesmer(output_list): return {"whole-cell": [output_list[0], output_list[1][..., 1:2]], "nuclear": [output_list[2], output_list[3][..., 1:2]]}

# =========================================================
# MESMER POSTPROCESSING
# =========================================================
def mesmer_postprocess(model_output, compartment="whole-cell", whole_cell_kwargs=None, nuclear_kwargs=None):
    whole_cell_kwargs = whole_cell_kwargs or {}
    nuclear_kwargs = nuclear_kwargs or {}

    if compartment == "whole-cell":
        return deep_watershed(model_output["whole-cell"], **whole_cell_kwargs)

    if compartment == "nuclear":
        return deep_watershed(model_output["nuclear"], **nuclear_kwargs)

    raise ValueError(f"Invalid compartment: {compartment}")

# =========================================================
# LOCAL MESMER CLASS
# =========================================================
class LocalMesmer(Application):
    def __init__(self, model_path):
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(
                f"Mesmer model does not exist: {model_path}"
            )

        if not model_path.is_dir():
            raise ValueError(
                f"Mesmer model path is not a directory: {model_path}"
            )

        model = tf.keras.models.load_model(model_path)

        super().__init__(
            model=model,
            model_image_shape=model.input_shape[1:],
            model_mpp=0.5,
            preprocessing_fn=None,
            postprocessing_fn=mesmer_postprocess,
            format_model_output_fn=format_output_mesmer,
        )

# =========================================================
# FIND MATCHING MEMBRANE TILE
# =========================================================
def find_matching_membrane(dataset_path, dapi_fname):
    mem_dir = Path(dataset_path) / "boost_membrane_tile"

    if not mem_dir.is_dir():
        raise FileNotFoundError(
            f"Membrane tile directory does not exist: {mem_dir}"
        )

    match = re.search(r"fov\d+_y\d+_x\d+", dapi_fname)

    if match is None:
        raise ValueError(
            f"Could not extract tile key from: {dapi_fname}"
        )

    key = match.group(0)
    matches = [
        f for f in mem_dir.iterdir()
        if key in f.name
    ]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No membrane tile found for {dapi_fname}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple membrane tiles found for {dapi_fname}: "
            f"{[f.name for f in matches]}"
        )

    return matches[0]

# =========================================================
# CELL FEATURES
# =========================================================
def extract_cell_features(seg_cells):
    rows = []

    for p in regionprops(seg_cells):
        cy, cx = p.centroid
        axis_ratio = (
            p.major_axis_length / p.minor_axis_length
            if p.minor_axis_length > 0
            else np.nan
        )

        rows.append({
            "cell_id": p.label,
            "cell_area": p.area,
            "centroid_x": cx,
            "centroid_y": cy,
            "eccentricity": p.eccentricity,
            "major_axis_length": p.major_axis_length,
            "minor_axis_length": p.minor_axis_length,
            "major_minor_axis_ratio": axis_ratio,
            "perimeter": p.perimeter,
            "convex_area": p.convex_area,
            "equivalent_diameter": p.equivalent_diameter,
            "solidity": p.solidity,
            "extent": p.extent,
            "orientation": p.orientation,
        })

    return pd.DataFrame(rows)

# =========================================================
# NUCLEUS FEATURES
# =========================================================
def extract_nucleus_features(seg_nuc):
    rows = []

    for p in regionprops(seg_nuc):
        cy, cx = p.centroid
        axis_ratio = (
            p.major_axis_length / p.minor_axis_length
            if p.minor_axis_length > 0
            else np.nan
        )

        rows.append({
            "nucleus_id": p.label,
            "nucleus_area": p.area,
            "centroid_x": cx,
            "centroid_y": cy,
            "eccentricity": p.eccentricity,
            "major_axis_length": p.major_axis_length,
            "minor_axis_length": p.minor_axis_length,
            "major_minor_axis_ratio": axis_ratio,
            "perimeter": p.perimeter,
            "convex_area": p.convex_area,
            "equivalent_diameter": p.equivalent_diameter,
            "solidity": p.solidity,
            "extent": p.extent,
            "orientation": p.orientation,
        })

    return pd.DataFrame(rows)

# =========================================================
# LOAD AND PREPROCESS ONE TILE
# =========================================================
def load_tile(dataset_path, fname):
    dataset_path = Path(dataset_path)
    dapi_path = dataset_path / "boost_dapi_tile" / fname

    if not dapi_path.exists():
        raise FileNotFoundError(
            f"DAPI tile does not exist: {dapi_path}"
        )

    mem_path = find_matching_membrane(
        dataset_path,
        fname,
    )

    try:
        dapi = tiff.imread(
            dapi_path
        ).squeeze().astype("float32")

        mem = tiff.imread(
            mem_path
        ).squeeze().astype("float32")
    except Exception as e:
        raise RuntimeError(
            f"Failed reading tile: {fname}"
        ) from e

    if dapi.size == 0:
        raise RuntimeError(
            f"DAPI tile is empty: {dapi_path}"
        )

    if mem.size == 0:
        raise RuntimeError(
            f"Membrane tile is empty: {mem_path}"
        )

    if dapi.ndim != 2:
        raise RuntimeError(
            f"DAPI tile is not 2D: {dapi_path}, "
            f"shape={dapi.shape}"
        )

    if mem.ndim != 2:
        raise RuntimeError(
            f"Membrane tile is not 2D: {mem_path}, "
            f"shape={mem.shape}"
        )

    if dapi.shape != mem.shape:
        raise RuntimeError(
            f"DAPI/membrane shape mismatch for {fname}: "
            f"{dapi.shape} vs {mem.shape}"
        )

    if not np.isfinite(dapi).all():
        raise RuntimeError(
            f"DAPI tile contains NaN or Inf: {dapi_path}"
        )

    if not np.isfinite(mem).all():
        raise RuntimeError(
            f"Membrane tile contains NaN or Inf: {mem_path}"
        )

    if np.max(dapi) == 0 or np.max(mem) == 0:
        return None

    img = np.expand_dims(
        np.stack(
            [dapi, mem],
            axis=-1,
        ),
        0,
    )

    try:
        img = percentile_threshold(
            img,
            percentile=99.9,
        )

        img = histogram_normalization(
            img,
            kernel_size=128,
        )
    except Exception as e:
        raise RuntimeError(
            f"Image preprocessing failed: {fname}"
        ) from e

    return img[0]

# =========================================================
# PROCESS ONE TILE
# =========================================================
def process_one_tile(dataset_path, fname, model):
    dataset_path = Path(dataset_path)

    img = load_tile(
        dataset_path,
        fname,
    )

    if img is None:
        return

    base = fname.replace(
        ".tif",
        "",
    )

    out_dir = dataset_path / "mesmer_results"
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cells_tif = out_dir / f"{base}_cells.tif"
    nuclei_tif = out_dir / f"{base}_nuclei.tif"
    cells_parquet = out_dir / f"{base}_cells.parquet"
    nuclei_parquet = out_dir / f"{base}_nuclei.parquet"

    if cells_parquet.exists() and nuclei_parquet.exists():
        return

    try:
        seg_cells = model._predict_segmentation(
            np.expand_dims(img, 0),
            batch_size=1,
            image_mpp=0.2125,
            postprocess_kwargs={
                "compartment": "whole-cell",
                "whole_cell_kwargs": {
                    "maxima_threshold": 0.075,
                    "maxima_smooth": 0,
                    "interior_threshold": 0.2,
                    "interior_smooth": 2,
                    "small_objects_threshold": 15,
                    "fill_holes_threshold": 15,
                    "radius": 2,
                },
            },
        )[0].squeeze()
    except Exception as e:
        raise RuntimeError(
            f"Mesmer whole-cell segmentation FAILED: {fname}"
        ) from e

    try:
        seg_nuc = model._predict_segmentation(
            np.expand_dims(img, 0),
            batch_size=1,
            image_mpp=0.2125,
            postprocess_kwargs={
                "compartment": "nuclear",
                "nuclear_kwargs": {
                    "maxima_threshold": 0.1,
                    "maxima_smooth": 0,
                    "interior_threshold": 0.2,
                    "interior_smooth": 2,
                    "small_objects_threshold": 15,
                    "fill_holes_threshold": 15,
                    "radius": 2,
                },
            },
        )[0].squeeze()
    except Exception as e:
        raise RuntimeError(
            f"Mesmer nuclear segmentation FAILED: {fname}"
        ) from e

    if seg_cells is None or seg_cells.size == 0:
        print(
            f"[REPORT] EMPTY CELL SEGMENTATION: {fname}"
        )
        return

    if seg_nuc is None or seg_nuc.size == 0:
        print(
            f"[REPORT] EMPTY NUCLEAR SEGMENTATION: {fname}"
        )
        return

    n_cells = int(np.max(seg_cells))
    n_nuclei = int(np.max(seg_nuc))

    if n_cells == 0 and n_nuclei == 0:
        print(f"[REPORT] NO CELLS + NO NUCLEI: {fname}")
        return

    if n_cells == 0:
        print(f"[REPORT] NO CELLS, NUCLEI PRESENT: " f"{fname} (max_nucleus_label={n_nuclei})"
        )
        return

    if n_nuclei == 0:
        print(f"[REPORT] CELLS PRESENT, NO NUCLEI: " f"{fname} (max_cell_label={n_cells})")
        return

    try:
        cell_df = extract_cell_features(
            seg_cells
        )

        nucleus_df = extract_nucleus_features(
            seg_nuc
        )

        tiff.imwrite(
            cells_tif,
            seg_cells.astype("uint16"),
        )

        tiff.imwrite(
            nuclei_tif,
            seg_nuc.astype("uint16"),
        )

        cell_df.to_parquet(
            cells_parquet,
            index=False,
        )

        nucleus_df.to_parquet(
            nuclei_parquet,
            index=False,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed writing outputs: {fname}"
        ) from e

    for output in [
        cells_tif,
        nuclei_tif,
        cells_parquet,
        nuclei_parquet,
    ]:
        if not output.exists():
            raise RuntimeError(
                f"Expected output was not created: {output}"
            )

# =========================================================
# PROCESS ALL ASSIGNED TILES
# =========================================================
def process_tiles(tile_list, model):
    for dataset_path, fname in tile_list:
        process_one_tile(
            dataset_path,
            fname,
            model,
        )

# =========================================================
# READ MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    suffix = manifest_path.suffix.lower()

    if suffix in [".tsv", ".txt"]:
        manifest = pd.read_csv(
            manifest_path,
            sep="\t",
        )
    elif suffix == ".csv":
        manifest = pd.read_csv(
            manifest_path
        )
    else:
        raise ValueError(
            "Manifest must be .tsv, .txt, or .csv"
        )

    required = {
        "sample_id",
        "path",
    }

    missing = required - set(
        manifest.columns
    )

    if missing:
        raise ValueError(
            f"Manifest is missing required columns: "
            f"{sorted(missing)}"
        )

    if manifest.empty:
        raise ValueError(
            "Manifest contains no datasets."
        )

    manifest["sample_id"] = (
        manifest["sample_id"]
        .astype(str)
        .str.strip()
    )

    manifest["path"] = (
        manifest["path"]
        .astype(str)
        .str.strip()
    )

    if manifest["sample_id"].duplicated().any():
        duplicated = manifest.loc[
            manifest["sample_id"].duplicated(),
            "sample_id",
        ].tolist()

        raise ValueError(
            f"Duplicate sample_id values in manifest: "
            f"{duplicated}"
        )

    for path in manifest["path"]:
        if not Path(path).is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {path}"
            )

    return manifest

# =========================================================
# FIND TILES FOR ONE DATASET
# =========================================================
def find_tiles_for_dataset(dataset_path):
    dataset_path = Path(dataset_path)

    dapi_dir = dataset_path / "boost_dapi_tile"
    mem_dir = dataset_path / "boost_membrane_tile"

    if not dapi_dir.is_dir():
        raise FileNotFoundError(
            f"DAPI tile directory does not exist: {dapi_dir}"
        )

    if not mem_dir.is_dir():
        raise FileNotFoundError(
            f"Membrane tile directory does not exist: {mem_dir}"
        )

    tile_files = sorted(
        dapi_dir.glob("*.tif")
    )

    if len(tile_files) == 0:
        raise RuntimeError(
            f"No DAPI .tif tiles found in: {dapi_dir}"
        )

    return [
        (str(dataset_path), f.name)
        for f in tile_files
    ]

# =========================================================
# MAIN
# =========================================================
def main(
    manifest,
    model_path,
    array_index,
    n_jobs,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    if n_jobs < 1:
        raise ValueError(
            "--n_jobs must be >= 1"
        )

    manifest_df = load_manifest(
        manifest
    )

    model_path = Path(
        model_path
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Mesmer model does not exist: {model_path}"
        )

    if not model_path.is_dir():
        raise ValueError(
            f"Mesmer model path is not a directory: {model_path}"
        )

    global_job_index = array_index - 1
    dataset_idx = global_job_index // n_jobs
    task_idx = global_job_index % n_jobs

    if dataset_idx >= len(manifest_df):
        raise IndexError(
            f"Array index {array_index} maps to dataset "
            f"index {dataset_idx}, but manifest contains "
            f"only {len(manifest_df)} datasets."
        )

    dataset_path = Path(
        manifest_df.iloc[dataset_idx]["path"]
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path does not exist: {dataset_path}"
        )

    tiles = find_tiles_for_dataset(
        dataset_path
    )

    split_tiles = np.array_split(
        tiles,
        n_jobs,
    )

    my_tiles = split_tiles[
        task_idx
    ].tolist()

    if len(my_tiles) == 0:
        return

    model = LocalMesmer(
        model_path
    )

    process_tiles(
        my_tiles,
        model,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mesmer cell and nuclear segmentation on tiled DAPI + membrane images using CPU.")
    parser.add_argument("--manifest", type=Path, required=True, help="Dataset manifest with sample_id and path.")
    parser.add_argument("--model_path", type=Path, required=True, help="Path to the Mesmer TensorFlow SavedModel directory.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, usually $LSB_JOBINDEX.")
    parser.add_argument("--n_jobs", type=int, default=50, help="Number of LSF jobs per dataset. Default: 50.")
    args = parser.parse_args()
    main(
        manifest=args.manifest,
        model_path=args.model_path,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
    )