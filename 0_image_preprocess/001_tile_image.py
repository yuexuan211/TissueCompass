#!/usr/bin/env python
import argparse
import os
from pathlib import Path
import numpy as np
from tifffile import imwrite, TiffFile
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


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
def generate_tile_coords(
    shape,
    crop_size=(1024, 1024),
    overlap=100,
):

    h, w = shape
    crop_h, crop_w = crop_size
    step_y = crop_h - overlap
    step_x = crop_w - overlap
    if step_y <= 0 or step_x <= 0:
        raise ValueError("Overlap must be smaller than crop size.")

    coords = []
    fov_counter = 0

    # -----------------------------------------------------
    # MAIN GRID
    # -----------------------------------------------------
    for y in range(
        0,
        h - crop_h + 1,
        step_y,
    ):

        for x in range(
            0,
            w - crop_w + 1,
            step_x,
        ):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM EDGE
    # -----------------------------------------------------
    if h % step_y != 0:

        y = h - crop_h
        for x in range(
            0,
            w - crop_w + 1,
            step_x,
        ):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # RIGHT EDGE
    # -----------------------------------------------------
    if w % step_x != 0:

        x = w - crop_w
        for y in range(
            0,
            h - crop_h + 1,
            step_y,
        ):
            coords.append((fov_counter, y, x))
            fov_counter += 1

    # -----------------------------------------------------
    # BOTTOM RIGHT
    # -----------------------------------------------------
    if h % step_y != 0 and w % step_x != 0:

        y = h - crop_h
        x = w - crop_w
        coords.append((fov_counter, y, x))

    return coords


# =========================================================
# PROCESS ONE GSM
# =========================================================
def process_gsm(
    gsm_path,
    task_id,
    crop_size,
    overlap,
    n_jobs,
):

    gsm_path = Path(gsm_path)

    # -----------------------------------------------------
    # FIND DAPI
    # -----------------------------------------------------
    dapi_files = sorted(
        [
            f
            for f in os.listdir(gsm_path)
            if f.endswith("ome.tif") and "ch0000_dapi" in f
        ]
    )

    # -----------------------------------------------------
    # FIND MEMBRANE
    # -----------------------------------------------------
    mem_files = sorted(
        [f for f in os.listdir(gsm_path) if f.endswith("ome.tif") and "ch0001_" in f]
    )

    if len(dapi_files) == 0:
        print(f"ERROR: No DAPI file found in {gsm_path}")
        return

    if len(mem_files) == 0:
        print(f"ERROR: No membrane file found in {gsm_path}")
        return

    if len(dapi_files) > 1:
        print(f"WARNING: Multiple DAPI files found. " f"Using: {dapi_files[0]}")

    if len(mem_files) > 1:
        print(f"WARNING: Multiple membrane files found. " f"Using: {mem_files[0]}")

    dapi_path = gsm_path / dapi_files[0]
    mem_path = gsm_path / mem_files[0]

    # -----------------------------------------------------
    # LOAD DAPI
    # -----------------------------------------------------

    with TiffFile(dapi_path) as tif:
        dapi = tif.pages[0].asarray()

    # -----------------------------------------------------
    # LOAD MEMBRANE
    # -----------------------------------------------------
    with TiffFile(mem_path) as tif:
        membrane = tif.pages[0].asarray()

    if dapi.shape != membrane.shape:

        raise ValueError(
            f"DAPI and membrane image dimensions do not match: "
            f"{dapi.shape} vs {membrane.shape}"
        )

    # -----------------------------------------------------
    # ENHANCE MEMBRANE
    # -----------------------------------------------------
    membrane = enhance_membrane(membrane)

    # -----------------------------------------------------
    # OUTPUT DIRECTORIES
    # -----------------------------------------------------
    dapi_out = gsm_path / "boost_dapi_tile"
    mem_out = gsm_path / "boost_membrane_tile"
    dapi_out.mkdir(exist_ok=True)
    mem_out.mkdir(exist_ok=True)

    # -----------------------------------------------------
    # GENERATE TILE COORDINATES
    # -----------------------------------------------------
    coords = generate_tile_coords(
        dapi.shape,
        crop_size=crop_size,
        overlap=overlap,
    )

    total_tiles = len(coords)

    if total_tiles == 0:
        print("ERROR: No tiles generated. " "Check image size and crop size.")
        return

    # -----------------------------------------------------
    # SPLIT TILES AMONG JOBS
    # -----------------------------------------------------
    split_coords = np.array_split(
        coords,
        n_jobs,
    )

    if task_id >= len(split_coords):
        print(f"ERROR: task_id {task_id} is outside " f"the available task range.")
        return

    my_tiles = split_coords[task_id]

    # -----------------------------------------------------
    # PROCESS TILES
    # -----------------------------------------------------
    for tile_number, (fov, y, x) in enumerate(
        my_tiles,
        start=1,
    ):

        dapi_crop = dapi[
            y : y + crop_size[0],
            x : x + crop_size[1],
        ]
        mem_crop = membrane[
            y : y + crop_size[0],
            x : x + crop_size[1],
        ]

        dapi_name = f"boost_dapi_fov{fov}_y{y}_x{x}.tif"
        mem_name = f"boost_membrane_fov{fov}_y{y}_x{x}.tif"

        imwrite(
            dapi_out / dapi_name,
            dapi_crop.astype(np.float32),
        )
        imwrite(
            mem_out / mem_name,
            mem_crop.astype(np.float32),
        )

        if tile_number == 1 or tile_number % 10 == 0 or tile_number == len(my_tiles):
            print(f"  [{tile_number}/{len(my_tiles)}] " f"fov={fov}, y={y}, x={x}")


# =========================================================
# MAIN
# =========================================================
def main(
    input_dir,
    array_index,
    n_jobs,
    crop_size,
    overlap,
):

    input_dir = Path(input_dir)

    # -----------------------------------------------------
    # CHECK ARRAY INDEX
    # -----------------------------------------------------
    if array_index < 1:
        raise ValueError("--array_index must be >= 1")
    global_job_index = array_index - 1

    # -----------------------------------------------------
    # FIND GSM DIRECTORIES
    # -----------------------------------------------------
    gsm_dirs = sorted(
        [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith("GSM")]
    )
    n_gsms = len(gsm_dirs)

    if n_gsms == 0:
        raise RuntimeError(f"No GSM folders found in: {input_dir}")

    # -----------------------------------------------------
    # MAP GLOBAL ARRAY INDEX
    # -----------------------------------------------------
    gsm_idx = global_job_index // n_jobs
    task_idx = global_job_index % n_jobs

    # -----------------------------------------------------
    # CHECK RANGE
    # -----------------------------------------------------
    if gsm_idx >= n_gsms:
        print(f"Array index {array_index} is outside " f"the required range.")
        print(f"Expected array indices: " f"1-{n_gsms * n_jobs}")
        return

    gsm = gsm_dirs[gsm_idx]

    # -----------------------------------------------------
    # PROCESS
    # -----------------------------------------------------
    process_gsm(
        gsm_path=gsm,
        task_id=task_idx,
        crop_size=crop_size,
        overlap=overlap,
        n_jobs=n_jobs,
    )


# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate DAPI and enhanced membrane " "tiles from GSM imaging datasets."
        )
    )

    parser.add_argument(
        "--input_dir",
        default=".",
        help=("Directory containing GSM folders. " "Default: current directory."),
    )

    parser.add_argument(
        "--array_index",
        type=int,
        required=True,
        help=(
            "1-based global job-array index. "
            "For LSF this is typically $LSB_JOBINDEX."
        ),
    )

    parser.add_argument(
        "--n_jobs",
        type=int,
        default=50,
        help=("Number of array jobs assigned to each GSM. " "Default: 50."),
    )

    parser.add_argument(
        "--crop_size",
        type=int,
        nargs=2,
        default=[1024, 1024],
        metavar=("HEIGHT", "WIDTH"),
        help=("Tile size in pixels. " "Default: 1024 1024."),
    )

    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help=("Tile overlap in pixels. " "Default: 100."),
    )

    args = parser.parse_args()

    crop_size = tuple(args.crop_size)

    main(
        input_dir=args.input_dir,
        array_index=args.array_index,
        n_jobs=args.n_jobs,
        crop_size=crop_size,
        overlap=args.overlap,
    )
