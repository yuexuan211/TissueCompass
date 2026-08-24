#!/usr/bin/env python
import os
import sys
import re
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

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# SETTINGS
# =========================================================
ROOT_DIR = "/path/to/your/tiled_images"

N_JOBS = 100

MODEL_PATH = "/path/to/your/mesmer/models"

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

        print("[INFO] Loading Mesmer model...")

        model = tf.keras.models.load_model(model_path)

        super().__init__(
            model=model,
            model_image_shape=model.input_shape[1:],
            model_mpp=0.5,
            preprocessing_fn=None,
            postprocessing_fn=mesmer_postprocess,
            format_model_output_fn=format_output_mesmer,
        )

        print("[INFO] Mesmer model loaded")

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
# PRODUCER
# =========================================================
def producer(
    tile_list,
    q,
):

    for gsm, fname in tile_list:

        try:

            # -------------------------------------------------
            # FILE PATHS
            # -------------------------------------------------

            dapi_path = os.path.join(
                gsm,
                "boost_dapi_tile",
                fname,
            )

            mem_path = find_matching_membrane(
                gsm,
                fname,
            )

            print(f"[LOAD] {gsm}/{fname}")

            if mem_path is None:

                print(f"[ERROR] No membrane match " f"for {gsm}/{fname}")

                continue

            # -------------------------------------------------
            # LOAD DAPI
            # -------------------------------------------------

            dapi = tiff.imread(dapi_path).squeeze().astype("float32")

            # -------------------------------------------------
            # LOAD MEMBRANE
            # -------------------------------------------------

            mem = tiff.imread(mem_path).squeeze().astype("float32")

            # -------------------------------------------------
            # CHECK EMPTY IMAGE
            # -------------------------------------------------

            if np.max(dapi) == 0 or np.max(mem) == 0:

                print(f"[SKIP] empty " f"{gsm}/{fname}")

                continue

            # -------------------------------------------------
            # STACK DAPI + MEMBRANE
            # -------------------------------------------------

            img = np.stack(
                [
                    dapi,
                    mem,
                ],
                axis=-1,
            )

            # Shape:
            #
            # (height, width, 2)
            #
            # channel 0 = DAPI
            # channel 1 = membrane

            # -------------------------------------------------
            # ADD BATCH DIMENSION
            # -------------------------------------------------

            img = np.expand_dims(
                img,
                0,
            )

            # Shape:
            #
            # (1, height, width, 2)

            # -------------------------------------------------
            # MESMER PREPROCESSING
            # -------------------------------------------------

            img = percentile_threshold(
                img,
                percentile=99.9,
            )

            img = histogram_normalization(
                img,
                kernel_size=128,
            )

            # -------------------------------------------------
            # REMOVE BATCH DIMENSION
            # -------------------------------------------------

            img = img[0]

            # -------------------------------------------------
            # PUT IMAGE INTO QUEUE
            # -------------------------------------------------

            q.put(
                (
                    gsm,
                    fname,
                    img,
                )
            )

        except Exception as e:

            print(f"[ERROR LOAD] " f"{gsm}/{fname}: {e}")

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

        gsm, fname, img = item

        # -----------------------------------------------------
        # OUTPUT DIRECTORY
        # -----------------------------------------------------

        base = fname.replace(
            ".tif",
            "",
        )

        out_dir = os.path.join(
            gsm,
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

        if os.path.exists(cells_parquet) and os.path.exists(nuclei_parquet):

            print(f"[SKIP] exists " f"{gsm}/{base}")

            continue

        print(f"[MODEL] " f"{gsm}/{fname}")

        try:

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

                print(f"[SAVE] cells: " f"{np.max(seg_cells)}")

            else:

                print("[INFO] " "No cells detected")

            # =================================================
            # SAVE NUCLEAR MASK
            # =================================================

            if np.max(seg_nuc) > 0:

                tiff.imwrite(
                    nuclei_tif,
                    seg_nuc.astype("uint16"),
                )

                print(f"[SAVE] nuclei: " f"{np.max(seg_nuc)}")

            else:

                print("[INFO] " "No nuclei detected")

            cell_df = extract_cell_features(seg_cells)

            cell_df.to_parquet(
                cells_parquet,
                index=False,
            )

            nucleus_df = extract_nucleus_features(seg_nuc)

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

            import traceback

            print(f"[ERROR MODEL] " f"{gsm}/{fname}")

            traceback.print_exc()

# =========================================================
# MAIN
# =========================================================
def main():

    # =====================================================
    # CHECK ARRAY INDEX
    # =====================================================

    if len(sys.argv) < 2:

        print("Missing array index")

        sys.exit(1)

    job_idx = int(sys.argv[1]) - 1

    # =====================================================
    # COLLECT ALL TILES
    # =====================================================

    all_tiles = []

    for gsm in os.listdir(ROOT_DIR):

        gsm_path = os.path.join(
            ROOT_DIR,
            gsm,
        )

        if not gsm.startswith("GSM") or not os.path.isdir(gsm_path):

            continue

        dapi_dir = os.path.join(
            gsm_path,
            "boost_dapi_tile",
        )

        mem_dir = os.path.join(
            gsm_path,
            "boost_membrane_tile",
        )

        if not (os.path.isdir(dapi_dir) and os.path.isdir(mem_dir)):

            continue

        for fname in os.listdir(dapi_dir):

            if fname.endswith(".tif"):

                all_tiles.append(
                    (
                        gsm_path,
                        fname,
                    )
                )

    all_tiles = sorted(all_tiles)

    # =====================================================
    # CHECK TILES
    # =====================================================

    if len(all_tiles) == 0:

        print("No tiles found. Exiting.")

        sys.exit(0)

    # =====================================================
    # JOB SPLIT
    # =====================================================

    tiles = all_tiles[job_idx::N_JOBS]

    if len(tiles) == 0:

        print(f"[EXIT] No tiles for " f"job {job_idx + 1}")

        sys.exit(0)

    # =====================================================
    # LOAD MESMER
    # =====================================================

    model = LocalMesmer(MODEL_PATH)

    # =====================================================
    # CREATE QUEUE
    # =====================================================

    q = Queue(maxsize=8)

    # =====================================================
    # START PRODUCER THREAD
    # =====================================================

    producer_thread = Thread(
        target=producer,
        args=(
            tiles,
            q,
        ),
    )

    producer_thread.start()

    # =====================================================
    # RUN CONSUMER
    # =====================================================

    consumer(
        q,
        model,
    )

    producer_thread.join()

# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":

    main()
