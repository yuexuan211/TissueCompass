#!/usr/bin/env python
import argparse
from pathlib import Path
import numpy as np
from tifffile import TiffFile, imwrite

def enhance_membrane(img):
    img = img.astype(np.float32)
    p1, p99 = np.percentile(img, (1, 99))
    img = (np.clip(img, p1, p99) - p1) / (p99 - p1 + 1e-8)
    return np.maximum(img**0.7 - 0.1, 0)

def generate_tile_coords(shape, crop_size, overlap):
    h, w = shape
    ch, cw = crop_size
    if ch > h or cw > w:
        raise ValueError("Crop size exceeds image dimensions.")
    ys, xs = list(range(0, h - ch + 1, ch - overlap)), list(range(0, w - cw + 1, cw - overlap))
    coords = [(y, x) for y in ys for x in xs]
    if ys[-1] != h - ch:
        coords.extend((h - ch, x) for x in xs)
    if xs[-1] != w - cw:
        coords.extend((y, w - cw) for y in ys)
    if ys[-1] != h - ch and xs[-1] != w - cw:
        coords.append((h - ch, w - cw))
    return coords

def find_image(path, channel):
    files = sorted(p for p in path.glob(f"*morphology_focus_{channel}*ome.tif") if p.is_file())
    if len(files) != 1:
        raise ValueError(f"Expected one image for channel {channel}; found {len(files)}.")
    with TiffFile(files[0]) as tif:
        return tif.pages[0].asarray()

def process_dataset(dataset_path, crop_size, overlap):
    path = Path(dataset_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {path}")
    if min(crop_size) <= 0 or not 0 <= overlap < min(crop_size):
        raise ValueError("Crop dimensions must be positive; overlap must be >= 0 and smaller than both dimensions.")
    dapi, membrane = find_image(path, "0000"), find_image(path, "0001")
    if dapi.ndim != 2 or membrane.ndim != 2 or dapi.shape != membrane.shape:
        raise ValueError("DAPI and membrane must be 2D images with matching dimensions.")
    coords = generate_tile_coords(dapi.shape, crop_size, overlap)
    membrane = enhance_membrane(membrane)
    dapi_out, mem_out = path / "boost_dapi_tile", path / "boost_membrane_tile"
    dapi_out.mkdir(exist_ok=True)
    mem_out.mkdir(exist_ok=True)
    ch, cw = crop_size
    for fov, (y, x) in enumerate(coords):
        suffix = f"fov{fov}_y{y}_x{x}.tif"
        imwrite(dapi_out / f"boost_dapi_{suffix}", dapi[y:y + ch, x:x + cw].astype(np.float32))
        imwrite(mem_out / f"boost_membrane_{suffix}", membrane[y:y + ch, x:x + cw].astype(np.float32))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate DAPI and enhanced membrane tiles.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--crop_size", type=int, nargs=2, default=[1024, 1024], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()
    process_dataset(args.dataset_path, tuple(args.crop_size), args.overlap)
