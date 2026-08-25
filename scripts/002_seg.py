#!/usr/bin/env python

import argparse
import os
import re
import traceback
import warnings
from pathlib import Path
from queue import Queue
from threading import Thread
import numpy as np
import pandas as pd
import tifffile as tiff
import tensorflow as tf
from skimage.measure import regionprops
from deepcell.applications import Application
from deepcell_toolbox.deep_watershed import deep_watershed
from deepcell_toolbox.processing import histogram_normalization, percentile_threshold

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# MESMER OUTPUT FORMAT
# =========================================================
def format_output_mesmer(output_list):
    return {"whole-cell": [output_list[0], output_list[1][..., 1:2]], "nuclear": [output_list[2], output_list[3][..., 1:2]]}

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
def find_matching_membrane(gsm_path, dapi_fname):
    mem_dir = os.path.join(gsm_path, "boost_membrane_tile")
    if not os.path.isdir(mem_dir):
        return None

    match = re.search(r"fov\d+_y\d+_x\d+", dapi_fname)
    if match is None:
        return None

    key = match.group(0)

    for fname in os.listdir(mem_dir):
        if key in fname:
            return os.path.join(mem_dir, fname)

    return None

# =========================================================
# CELL FEATURES
# =========================================================
def extract_cell_features(seg_cells):
    rows = []

    for p in regionprops(seg_cells):
        cy, cx = p.centroid
        axis_ratio = p.major_axis_length / p.minor_axis_length if p.minor_axis_length > 0 else np.nan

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
        axis_ratio = p.major_axis_length / p.minor_axis_length if p.minor_axis_length > 0 else np.nan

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
def load_tile(gsm_path, fname):
    dapi_path = os.path.join(gsm_path, "boost_dapi_tile", fname)
    mem_path = find_matching_membrane(gsm_path, fname)

    if mem_path is None:
        return None

    dapi = tiff.imread(dapi_path).squeeze().astype("float32")
    mem = tiff.imread(mem_path).squeeze().astype("float32")

    if np.max(dapi) == 0 or np.max(mem) == 0:
        return None

    if dapi.shape != mem.shape:
        return None

    img = np.stack([dapi, mem], axis=-1)
    img = np.expand_dims(img, 0)
    img = percentile_threshold(img, percentile=99.9)
    img = histogram_normalization(img, kernel_size=128)

    return img[0]

# =========================================================
# PRODUCER
# =========================================================
def producer(tile_list, q):
    for gsm_path, fname in tile_list:
        try:
            img = load_tile(gsm_path, fname)

            if img is not None:
                q.put((gsm_path, fname, img))

        except Exception:
            traceback.print_exc()

    q.put(None)

# =========================================================
# CONSUMER
# =========================================================
def consumer(q, model):
    while True:
        item = q.get()

        if item is None:
            break

        gsm_path, fname, img = item
        base = fname.replace(".tif", "")
        out_dir = os.path.join(gsm_path, "mesmer_results")
        os.makedirs(out_dir, exist_ok=True)

        cells_tif = os.path.join(out_dir, f"{base}_cells.tif")
        nuclei_tif = os.path.join(out_dir, f"{base}_nuclei.tif")
        cells_parquet = os.path.join(out_dir, f"{base}_cells.parquet")
        nuclei_parquet = os.path.join(out_dir, f"{base}_nuclei.parquet")

        if os.path.exists(cells_parquet) and os.path.exists(nuclei_parquet):
            continue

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

            if np.max(seg_cells) > 0:
                tiff.imwrite(cells_tif, seg_cells.astype("uint16"))

            if np.max(seg_nuc) > 0:
                tiff.imwrite(nuclei_tif, seg_nuc.astype("uint16"))

            cell_df = extract_cell_features(seg_cells)
            nucleus_df = extract_nucleus_features(seg_nuc)

            cell_df.to_parquet(cells_parquet, index=False)
            nucleus_df.to_parquet(nuclei_parquet, index=False)

        except Exception:
            traceback.print_exc()

# =========================================================
# READ MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if manifest_path.suffix.lower() in [".tsv", ".txt"]:
        manifest = pd.read_csv(manifest_path, sep="\t")
    elif manifest_path.suffix.lower() == ".csv":
        manifest = pd.read_csv(manifest_path)
    else:
        raise ValueError("Manifest must be .tsv, .txt, or .csv")

    required = ["gsm", "gsm_path"]
    missing = [c for c in required if c not in manifest.columns]

    if missing:
        raise ValueError(f"Manifest missing required columns: {missing}")

    manifest = manifest.drop_duplicates("gsm").reset_index(drop=True)

    if len(manifest) == 0:
        raise ValueError("Manifest contains no datasets")

    return manifest

# =========================================================
# FIND TILES FOR ONE GSM
# =========================================================
def find_tiles_for_gsm(gsm_path):
    gsm_path = Path(gsm_path)
    dapi_dir = gsm_path / "boost_dapi_tile"
    mem_dir = gsm_path / "boost_membrane_tile"

    if not dapi_dir.is_dir():
        return []

    if not mem_dir.is_dir():
        return []

    tile_files = sorted(dapi_dir.glob("*.tif"))

    return [(str(gsm_path), f.name) for f in tile_files]

# =========================================================
# MAIN
# =========================================================
def main(manifest, model_path, array_index, n_jobs, queue_size):
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    if n_jobs < 1:
        raise ValueError("--n_jobs must be >= 1")

    manifest_df = load_manifest(manifest)

    global_job_index = array_index - 1
    gsm_idx = global_job_index // n_jobs
    task_idx = global_job_index % n_jobs

    if gsm_idx >= len(manifest_df):
        raise IndexError(
            f"Array index {array_index} maps to GSM index {gsm_idx + 1}, "
            f"but manifest contains only {len(manifest_df)} GSM datasets."
        )

    gsm_path = Path(manifest_df.iloc[gsm_idx]["gsm_path"])

    if not gsm_path.exists():
        raise FileNotFoundError(f"GSM path does not exist: {gsm_path}")

    tiles = find_tiles_for_gsm(gsm_path)

    if len(tiles) == 0:
        return

    split_tiles = np.array_split(tiles, n_jobs)

    if task_idx >= len(split_tiles):
        return

    my_tiles = split_tiles[task_idx].tolist()

    if len(my_tiles) == 0:
        return

    model = LocalMesmer(model_path)

    q = Queue(maxsize=queue_size)

    producer_thread = Thread(target=producer, args=(my_tiles, q))
    producer_thread.start()

    consumer(q, model)

    producer_thread.join()

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mesmer cell and nuclear segmentation on tiled DAPI + membrane images.")
    parser.add_argument("--manifest", type=Path, required=True, help="Dataset manifest containing gsm and gsm_path columns.")
    parser.add_argument("--model_path", type=Path, required=True, help="Path to the Mesmer TensorFlow model.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based global LSF array index, usually $LSB_JOBINDEX.")
    parser.add_argument("--n_jobs", type=int, default=50, help="Number of LSF jobs assigned to each GSM. Default: 50.")
    parser.add_argument("--queue_size", type=int, default=8, help="Maximum number of preprocessed images held in memory. Default: 8.")

    args = parser.parse_args()

    main(
        manifest=args.manifest,
        model_path=args.model_path,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
        queue_size=args.queue_size,
    )