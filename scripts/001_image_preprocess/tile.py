#!/usr/bin/env python

import numpy as np
import os
import sys
from pathlib import Path
from tifffile import imwrite, TiffFile
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# =========================================================
# SETTINGS
# =========================================================
CROP_SIZE = (1024, 1024)
OVERLAP = 100
N_JOBS = 50

# =========================================================
# MEMBRANE ENHANCEMENT
# =========================================================
def enhance_membrane(img):

    img = img.astype(np.float32)
    p1, p99 = np.percentile(img, (1, 99))
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)
    img = img**0.7
    img = img - 0.1
    img[img < 0] = 0

    return img

# =========================================================
# GENERATE TILE COORDINATES
# =========================================================
def generate_tile_coords(shape, crop_size=(1024, 1024), overlap=100):

    h, w = shape

    step_y = crop_size[0] - overlap
    step_x = crop_size[1] - overlap

    coords = []

    fov_counter = 0

    # -----------------------------------------------------
    # MAIN GRID
    # -----------------------------------------------------
    for y in range(0, h - crop_size[0] + 1, step_y):

        for x in range(0, w - crop_size[1] + 1, step_x):

            coords.append((fov_counter, y, x))

            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM EDGE
    # -----------------------------------------------------
    if h % step_y != 0:

        for x in range(0, w - crop_size[1] + 1, step_x):

            y = h - crop_size[0]

            coords.append((fov_counter, y, x))

            fov_counter += 1

    # -----------------------------------------------------
    # RIGHT EDGE
    # -----------------------------------------------------
    if w % step_x != 0:

        for y in range(0, h - crop_size[0] + 1, step_y):

            x = w - crop_size[1]

            coords.append((fov_counter, y, x))

            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM RIGHT
    # -----------------------------------------------------
    if h % step_y != 0 and w % step_x != 0:

        y = h - crop_size[0]
        x = w - crop_size[1]

        coords.append((fov_counter, y, x))

    return coords


# =========================================================
# PROCESS ONE GSM
# =========================================================
def process_gsm(gsm_path, task_id):

    # -----------------------------------------------------
    # FIND FILES
    # -----------------------------------------------------
    dapi_files = sorted(
        [
            f
            for f in os.listdir(gsm_path)
            if f.endswith("ome.tif") and "ch0000_dapi" in f
        ]
    )

    mem_files = sorted(
        [f for f in os.listdir(gsm_path) if f.endswith("ome.tif") and "ch0001_" in f]
    )

    if len(dapi_files) == 0 or len(mem_files) == 0:

        print("ERROR: missing morphology files")

        return

    dapi_path = Path(gsm_path) / dapi_files[0]

    mem_path = Path(gsm_path) / mem_files[0]

    # -----------------------------------------------------
    # LOAD IMAGES
    # -----------------------------------------------------
    with TiffFile(dapi_path) as tif:

        dapi = tif.pages[0].asarray()

    with TiffFile(mem_path) as tif:

        membrane = tif.pages[0].asarray()

    print("DAPI shape:", dapi.shape)

    # -----------------------------------------------------
    # ENHANCE MEMBRANE
    # -----------------------------------------------------
    membrane = enhance_membrane(membrane)

    # -----------------------------------------------------
    # OUTPUT DIRS
    # -----------------------------------------------------
    dapi_out = Path(gsm_path) / "boost_dapi_tile"

    mem_out = Path(gsm_path) / "boost_membrane_tile"

    dapi_out.mkdir(exist_ok=True)

    mem_out.mkdir(exist_ok=True)

    # -----------------------------------------------------
    # GENERATE ALL TILE COORDS
    # -----------------------------------------------------
    coords = generate_tile_coords(dapi.shape, crop_size=CROP_SIZE, overlap=OVERLAP)

    print(f"Total tiles: {len(coords)}")

    # -----------------------------------------------------
    # SPLIT INTO 50 JOBS
    # -----------------------------------------------------
    split_coords = np.array_split(coords, N_JOBS)

    my_tiles = split_coords[task_id]

    print(f"My tiles: {len(my_tiles)}")

    # -----------------------------------------------------
    # PROCESS ONLY MY TILES
    # -----------------------------------------------------
    for fov, y, x in my_tiles:

        dapi_crop = dapi[y : y + CROP_SIZE[0], x : x + CROP_SIZE[1]]

        mem_crop = membrane[y : y + CROP_SIZE[0], x : x + CROP_SIZE[1]]

        dapi_name = f"boost_dapi_fov{fov}_y{y}_x{x}.tif"

        mem_name = f"boost_membrane_fov{fov}_y{y}_x{x}.tif"

        imwrite(dapi_out / dapi_name, dapi_crop.astype(np.float32))

        imwrite(mem_out / mem_name, mem_crop.astype(np.float32))

    print("Finished task")


# =========================================================
# MAIN
# =========================================================
def main():

    # -----------------------------------------------------
    # GET ARRAY INDEX
    # -----------------------------------------------------
    if len(sys.argv) < 2:

        print("Missing array index")

        sys.exit(1)

    global_job_index = int(sys.argv[1]) - 1

    # -----------------------------------------------------
    # FIND GSMS
    # -----------------------------------------------------
    gsm_dirs = sorted(
        [d for d in Path(".").iterdir() if d.is_dir() and d.name.startswith("GSM")]
    )

    n_gsms = len(gsm_dirs)

    if n_gsms == 0:

        print("No GSM folders found")

        sys.exit(1)

    # -----------------------------------------------------
    # MAP GLOBAL INDEX
    # -----------------------------------------------------
    gsm_idx = global_job_index // N_JOBS

    task_idx = global_job_index % N_JOBS

    if gsm_idx >= n_gsms:

        sys.exit(0)

    gsm = gsm_dirs[gsm_idx]

    # -----------------------------------------------------
    # RUN
    # -----------------------------------------------------
    process_gsm(gsm, task_idx)

# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()

