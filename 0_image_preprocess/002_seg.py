#!/usr/bin/env python

import argparse
import os
import re
import traceback
import warnings
import numpy as np
import pandas as pd
import tifffile as tiff
from queue import Queue
from threading import Thread
import tensorflow as tf
from skimage.measure import regionprops
from deepcell.applications import Application
from deepcell_toolbox.deep_watershed import deep_watershed
from deepcell_toolbox.processing import (
    histogram_normalization,
    percentile_threshold,
)

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
)


# =========================================================
# MESMER OUTPUT FORMAT
# =========================================================
def format_output_mesmer(output_list):
    return {
        "whole-cell": [
            output_list[0],
            output_list[1][..., 1:2],
        ],
        "nuclear": [
            output_list[2],
            output_list[3][..., 1:2],
        ],
    }


# =========================================================
# MESMER POSTPROCESSING
# =========================================================
def mesmer_postprocess(
    model_output,
    compartment="whole-cell",
    whole_cell_kwargs=None,
    nuclear_kwargs=None,
):

    if whole_cell_kwargs is None:
        whole_cell_kwargs = {}

    if nuclear_kwargs is None:
        nuclear_kwargs = {}

    if compartment == "whole-cell":
        return deep_watershed(
            model_output["whole-cell"],
            **whole_cell_kwargs,
        )

    elif compartment == "nuclear":
        return deep_watershed(
            model_output["nuclear"],
            **nuclear_kwargs,
        )

    else:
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
def find_matching_membrane(
    gsm_path,
    dapi_fname,
):

    mem_dir = os.path.join(
        gsm_path,
        "boost_membrane_tile",
    )

    if not os.path.isdir(mem_dir):
        return None

    match = re.search(
        r"fov\d+_y\d+_x\d+",
        dapi_fname,
    )

    if match is None:
        return None

    key = match.group(0)

    for fname in os.listdir(mem_dir):
        if key in fname:
            return os.path.join(
                mem_dir,
                fname,
            )
    return None


# =========================================================
# CELL FEATURES
# =========================================================
def extract_cell_features(
    seg_cells,
):

    rows = []

    for p in regionprops(seg_cells):
        cy, cx = p.centroid
        if p.minor_axis_length > 0:
            axis_ratio = p.major_axis_length / p.minor_axis_length
        else:
            axis_ratio = np.nan

        rows.append(
            {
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
            }
        )

    return pd.DataFrame(rows)


# =========================================================
# NUCLEUS FEATURES
# =========================================================
def extract_nucleus_features(
    seg_nuc,
):

    rows = []

    for p in regionprops(seg_nuc):
        cy, cx = p.centroid
        if p.minor_axis_length > 0:
            axis_ratio = p.major_axis_length / p.minor_axis_length

        else:
            axis_ratio = np.nan

        rows.append(
            {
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
            }
        )

    return pd.DataFrame(rows)


# =========================================================
# LOAD AND PREPROCESS ONE TILE
# =========================================================
def load_tile(
    gsm_path,
    fname,
):

    dapi_path = os.path.join(
        gsm_path,
        "boost_dapi_tile",
        fname,
    )

    mem_path = find_matching_membrane(
        gsm_path,
        fname,
    )

    if mem_path is None:
        print(f"[ERROR] No membrane match: " f"{gsm_path}/{fname}")
        return None

    # -----------------------------------------------------
    # LOAD IMAGES
    # -----------------------------------------------------
    dapi = tiff.imread(dapi_path).squeeze().astype("float32")
    mem = tiff.imread(mem_path).squeeze().astype("float32")

    # -----------------------------------------------------
    # CHECK EMPTY IMAGE
    # -----------------------------------------------------
    if np.max(dapi) == 0:
        print(f"[SKIP] Empty DAPI: " f"{gsm_path}/{fname}")
        return None

    if np.max(mem) == 0:
        print(f"[SKIP] Empty membrane: " f"{gsm_path}/{fname}")
        return None

    # -----------------------------------------------------
    # CHECK IMAGE SIZE
    # -----------------------------------------------------
    if dapi.shape != mem.shape:
        print(
            f"[ERROR] Shape mismatch: "
            f"{gsm_path}/{fname}: "
            f"DAPI={dapi.shape}, "
            f"membrane={mem.shape}"
        )
        return None

    # -----------------------------------------------------
    # STACK DAPI + MEMBRANE
    # -----------------------------------------------------
    img = np.stack(
        [
            dapi,
            mem,
        ],
        axis=-1,
    )

    # -----------------------------------------------------
    # ADD BATCH DIMENSION
    # -----------------------------------------------------
    img = np.expand_dims(
        img,
        0,
    )

    # -----------------------------------------------------
    # MESMER PREPROCESSING
    # -----------------------------------------------------
    img = percentile_threshold(
        img,
        percentile=99.9,
    )

    img = histogram_normalization(
        img,
        kernel_size=128,
    )

    # -----------------------------------------------------
    # REMOVE BATCH DIMENSION
    # -----------------------------------------------------
    img = img[0]

    return img


# =========================================================
# PRODUCER
# =========================================================
def producer(
    tile_list,
    q,
):

    for gsm_path, fname in tile_list:

        try:

            img = load_tile(
                gsm_path,
                fname,
            )

            if img is None:

                continue

            # -------------------------------------------------
            # PUT IMAGE INTO QUEUE
            # -------------------------------------------------
            q.put(
                (
                    gsm_path,
                    fname,
                    img,
                )
            )

        except Exception as e:

            print(f"[ERROR LOAD] " f"{gsm_path}/{fname}: {e}")

            traceback.print_exc()

    # ---------------------------------------------------------
    # SIGNAL CONSUMER TO STOP
    # ---------------------------------------------------------
    q.put(None)


# =========================================================
# CONSUMER
# =========================================================
def consumer(
    q,
    model,
):

    while True:

        item = q.get()

        if item is None:

            break

        gsm_path, fname, img = item

        # -----------------------------------------------------
        # OUTPUT DIRECTORY
        # -----------------------------------------------------
        base = fname.replace(
            ".tif",
            "",
        )

        out_dir = os.path.join(
            gsm_path,
            "mesmer_results",
        )

        os.makedirs(
            out_dir,
            exist_ok=True,
        )

        cells_tif = os.path.join(
            out_dir,
            f"{base}_cells.tif",
        )

        nuclei_tif = os.path.join(
            out_dir,
            f"{base}_nuclei.tif",
        )

        cells_parquet = os.path.join(
            out_dir,
            f"{base}_cells.parquet",
        )

        nuclei_parquet = os.path.join(
            out_dir,
            f"{base}_nuclei.parquet",
        )

        # -----------------------------------------------------
        # SKIP COMPLETED TILE
        # -----------------------------------------------------
        if os.path.exists(cells_parquet) and os.path.exists(nuclei_parquet):

            print(f"[SKIP] Exists: " f"{gsm_path}/{base}")

            continue

        try:

            # =================================================
            # WHOLE-CELL SEGMENTATION
            # =================================================
            seg_cells = model._predict_segmentation(
                np.expand_dims(
                    img,
                    0,
                ),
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

            # =================================================
            # NUCLEAR SEGMENTATION
            # =================================================
            seg_nuc = model._predict_segmentation(
                np.expand_dims(
                    img,
                    0,
                ),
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

            # =================================================
            # SAVE CELL MASK
            # =================================================
            if np.max(seg_cells) > 0:
                tiff.imwrite(
                    cells_tif,
                    seg_cells.astype("uint16"),
                )
                print(f"[SAVE] cells: " f"{gsm_path}/{base} " f"n={np.max(seg_cells)}")
            else:
                print(f"[INFO] No cells detected: " f"{gsm_path}/{base}")

            # =================================================
            # SAVE NUCLEAR MASK
            # =================================================
            if np.max(seg_nuc) > 0:
                tiff.imwrite(
                    nuclei_tif,
                    seg_nuc.astype("uint16"),
                )
                print(f"[SAVE] nuclei: " f"{gsm_path}/{base} " f"n={np.max(seg_nuc)}")
            else:
                print(f"[INFO] No nuclei detected: " f"{gsm_path}/{base}")

            # =================================================
            # EXTRACT FEATURES
            # =================================================
            cell_df = extract_cell_features(seg_cells)
            nucleus_df = extract_nucleus_features(seg_nuc)

            # =================================================
            # SAVE FEATURES
            # =================================================
            cell_df.to_parquet(
                cells_parquet,
                index=False,
            )

            nucleus_df.to_parquet(
                nuclei_parquet,
                index=False,
            )

            # =================================================
            # SUMMARY
            # =================================================
            n_cells = len(cell_df)
            n_nuclei = len(nucleus_df)

        except Exception as e:
            print(f"[ERROR MODEL] " f"{gsm_path}/{fname}")
            print(f"Exception: {e}")
            traceback.print_exc()


# =========================================================
# FIND ALL TILES
# =========================================================
def find_all_tiles(
    root_dir,
):

    root_dir = os.path.abspath(root_dir)

    all_tiles = []

    gsm_dirs = sorted(
        [
            d
            for d in os.listdir(root_dir)
            if d.startswith("GSM") and os.path.isdir(os.path.join(root_dir, d))
        ]
    )

    for gsm in gsm_dirs:

        gsm_path = os.path.join(
            root_dir,
            gsm,
        )

        dapi_dir = os.path.join(
            gsm_path,
            "boost_dapi_tile",
        )

        mem_dir = os.path.join(
            gsm_path,
            "boost_membrane_tile",
        )

        if not os.path.isdir(dapi_dir):
            print(f"[SKIP] Missing DAPI directory: " f"{gsm_path}")
            continue

        if not os.path.isdir(mem_dir):
            print(f"[SKIP] Missing membrane directory: " f"{gsm_path}")
            continue

        tile_files = sorted(
            [fname for fname in os.listdir(dapi_dir) if fname.endswith(".tif")]
        )

        for fname in tile_files:

            all_tiles.append(
                (
                    gsm_path,
                    fname,
                )
            )

    return sorted(all_tiles)


# =========================================================
# MAIN
# =========================================================
def main(
    root_dir,
    model_path,
    array_index,
    n_jobs,
    queue_size,
):

    # -----------------------------------------------------
    # CHECK ARRAY INDEX
    # -----------------------------------------------------
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")

    if n_jobs < 1:
        raise ValueError("--n_jobs must be >= 1")

    # -----------------------------------------------------
    # CONVERT LSF 1-BASED INDEX TO PYTHON 0-BASED INDEX
    # -----------------------------------------------------
    job_idx = array_index - 1
    all_tiles = find_all_tiles(root_dir)

    # -----------------------------------------------------
    # CHECK TILES
    # -----------------------------------------------------
    if len(all_tiles) == 0:
        print("No tiles found. Exiting.")
        return

    tiles = all_tiles[job_idx::n_jobs]

    if len(tiles) == 0:
        print(f"[EXIT] No tiles assigned to " f"array job {array_index}")
        return

    # -----------------------------------------------------
    # LOAD MESMER
    # -----------------------------------------------------
    model = LocalMesmer(model_path)

    # -----------------------------------------------------
    # CREATE QUEUE
    # -----------------------------------------------------
    q = Queue(maxsize=queue_size)

    # -----------------------------------------------------
    # START PRODUCER
    # -----------------------------------------------------
    producer_thread = Thread(
        target=producer,
        args=(
            tiles,
            q,
        ),
    )

    producer_thread.start()

    # -----------------------------------------------------
    # RUN CONSUMER
    # -----------------------------------------------------
    consumer(
        q,
        model,
    )

    # -----------------------------------------------------
    # WAIT FOR PRODUCER
    # -----------------------------------------------------
    producer_thread.join()


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run Mesmer cell and nuclear segmentation "
            "on tiled DAPI + membrane images."
        )
    )

    parser.add_argument(
        "--root_dir",
        required=True,
        help=("Root directory containing GSM folders."),
    )

    parser.add_argument(
        "--model_path",
        required=True,
        help=("Path to the Mesmer TensorFlow model."),
    )

    parser.add_argument(
        "--array_index",
        type=int,
        required=True,
        help=("1-based global LSF array index. " "Typically $LSB_JOBINDEX."),
    )

    parser.add_argument(
        "--n_jobs",
        type=int,
        default=100,
        help=("Total number of parallel jobs. " "Default: 100."),
    )

    parser.add_argument(
        "--queue_size",
        type=int,
        default=8,
        help=("Maximum number of preprocessed images " "held in memory. Default: 8."),
    )

    args = parser.parse_args()

    main(
        root_dir=args.root_dir,
        model_path=args.model_path,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
        queue_size=args.queue_size,
    )
