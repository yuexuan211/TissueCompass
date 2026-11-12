#!/usr/bin/env python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import re
from pathlib import Path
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

def format_output_mesmer(outputs):
    return {"whole-cell": [outputs[0], outputs[1][..., 1:2]], "nuclear": [outputs[2], outputs[3][..., 1:2]]}

def mesmer_postprocess(outputs, compartment="whole-cell", whole_cell_kwargs=None, nuclear_kwargs=None):
    if compartment not in ("whole-cell", "nuclear"):
        raise ValueError(f"Invalid compartment: {compartment}")
    kwargs = whole_cell_kwargs if compartment == "whole-cell" else nuclear_kwargs
    return deep_watershed(outputs[compartment], **(kwargs or {}))

class LocalMesmer(Application):
    def __init__(self, model_path):
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f"Mesmer model directory does not exist: {model_path}")
        model = tf.keras.models.load_model(model_path)
        super().__init__(model=model, model_image_shape=model.input_shape[1:], model_mpp=0.5, preprocessing_fn=None,
                         postprocessing_fn=mesmer_postprocess, format_model_output_fn=format_output_mesmer)

def extract_features(labels, kind):
    rows = []
    for p in regionprops(labels):
        cy, cx = p.centroid
        rows.append({
            f"{kind}_id": p.label, f"{kind}_area": p.area, "centroid_x": cx, "centroid_y": cy,
            "eccentricity": p.eccentricity, "major_axis_length": p.major_axis_length, "minor_axis_length": p.minor_axis_length,
            "major_minor_axis_ratio": p.major_axis_length / p.minor_axis_length if p.minor_axis_length > 0 else np.nan,
            "perimeter": p.perimeter, "convex_area": p.convex_area, "equivalent_diameter": p.equivalent_diameter,
            "solidity": p.solidity, "extent": p.extent, "orientation": p.orientation,
        })
    return pd.DataFrame(rows)

def load_tile(dapi_path, mem_dir):
    match = re.search(r"fov\d+_y\d+_x\d+", dapi_path.name)
    if match is None:
        raise ValueError(f"Invalid tile filename: {dapi_path.name}")
    mem_path = mem_dir / f"boost_membrane_{match.group(0)}.tif"
    if not mem_path.is_file():
        raise FileNotFoundError(f"Membrane tile does not exist: {mem_path}")
    dapi, mem = [tiff.imread(p).squeeze().astype(np.float32) for p in (dapi_path, mem_path)]
    if dapi.ndim != 2 or mem.ndim != 2 or dapi.shape != mem.shape or not dapi.size:
        raise ValueError(f"Expected nonempty, matching 2D tiles: {dapi_path.name}")
    if not np.isfinite(dapi).all() or not np.isfinite(mem).all():
        raise ValueError(f"Tile contains NaN or Inf: {dapi_path.name}")
    if dapi.max() == 0 or mem.max() == 0:
        return None
    img = np.stack([dapi, mem], axis=-1)[None]
    return histogram_normalization(percentile_threshold(img, percentile=99.9), kernel_size=128)

def segment(img, model, compartment):
    kwargs = dict(maxima_threshold=0.075 if compartment == "whole-cell" else 0.1, maxima_smooth=0,
                  interior_threshold=0.2, interior_smooth=2, small_objects_threshold=15, fill_holes_threshold=15, radius=2)
    key = "whole_cell_kwargs" if compartment == "whole-cell" else "nuclear_kwargs"
    return model._predict_segmentation(img, batch_size=1, image_mpp=0.2125,
                                       postprocess_kwargs={"compartment": compartment, key: kwargs})[0].squeeze()

def process_tile(dapi_path, mem_dir, out_dir, model):
    base = dapi_path.stem
    outputs = [out_dir / f"{base}_{kind}.{ext}" for kind in ("cells", "nuclei") for ext in ("tif", "parquet")]
    if all(p.exists() for p in outputs):
        return
    img = load_tile(dapi_path, mem_dir)
    if img is None:
        return
    cells, nuclei = segment(img, model, "whole-cell"), segment(img, model, "nuclear")
    if not cells.size or not nuclei.size or cells.max() == 0 or nuclei.max() == 0:
        return
    for labels, kind, name in ((cells, "cell", "cells"), (nuclei, "nucleus", "nuclei")):
        dtype = np.uint16 if labels.max() <= np.iinfo(np.uint16).max else np.uint32
        tiff.imwrite(out_dir / f"{base}_{name}.tif", labels.astype(dtype))
        extract_features(labels, kind).to_parquet(out_dir / f"{base}_{name}.parquet", index=False)

def main(dataset_path, model_path):
    path = Path(dataset_path)
    dapi_dir, mem_dir, out_dir = path / "boost_dapi_tile", path / "boost_membrane_tile", path / "mesmer_results"
    for directory in (dapi_dir, mem_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Tile directory does not exist: {directory}")
    tiles = sorted(p for p in dapi_dir.glob("*.tif") if p.is_file())
    if not tiles:
        raise ValueError(f"No DAPI tiles found: {dapi_dir}")
    model = LocalMesmer(model_path)
    out_dir.mkdir(exist_ok=True)
    for tile in tiles:
        process_tile(tile, mem_dir, out_dir, model)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run whole-cell segmentation using Mesmer.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--model_path", type=Path, required=True)
    args = parser.parse_args()
    main(args.dataset_path, args.model_path)