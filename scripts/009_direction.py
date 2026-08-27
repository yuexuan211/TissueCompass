#!/usr/bin/env python

import argparse
import ast
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("default")
# =========================================================
# HELPER FUNCTIONS
# =========================================================
def parse_boundary(boundary):
    if boundary is None:
        return None

    if isinstance(boundary, str):
        try:
            boundary = ast.literal_eval(boundary)
        except Exception:
            return None

    try:
        arr = np.asarray(boundary)
    except Exception:
        return None

    if arr.dtype == object:
        try:
            arr = np.vstack(arr)
        except Exception:
            return None

    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 3:
        return None

    try:
        return arr.astype(float)
    except Exception:
        return None

def ray_polygon_intersection(cx, cy, theta, boundary_xy):
    px = boundary_xy[:, 0] - cx
    py = boundary_xy[:, 1] - cy

    x1, y1 = px, py
    x2, y2 = np.roll(px, -1), np.roll(py, -1)

    dx_edge = x2 - x1
    dy_edge = y2 - y1

    R_out = np.zeros_like(theta)

    for i, th in enumerate(theta):
        dx_ray = np.cos(th)
        dy_ray = np.sin(th)

        denom = (
            dx_ray * dy_edge
            - dy_ray * dx_edge
        )

        mask = np.abs(denom) > 1e-8

        if not np.any(mask):
            continue

        t = (
            x1 * dy_edge
            - y1 * dx_edge
        ) / denom

        u = (
            x1 * dy_ray
            - y1 * dx_ray
        ) / denom

        valid = (
            (t > 0)
            & (u >= 0)
            & (u <= 1)
            & mask
        )

        if np.any(valid):
            R_out[i] = np.min(
                t[valid]
            )
        else:
            R_out[i] = np.max(
                np.sqrt(px**2 + py**2)
            )

    return R_out

def fit_von_mises_weighted(theta, weights):
    W = np.sum(weights)

    if W == 0 or len(theta) < 5:
        return None, None, None

    C = np.sum(
        weights * np.cos(theta)
    )

    S = np.sum(
        weights * np.sin(theta)
    )

    mu = np.arctan2(S, C)

    R = np.sqrt(
        C**2 + S**2
    )

    R_bar = R / W

    if R_bar < 0.53:
        kappa = (
            2 * R_bar
            + R_bar**3
            + (5 * R_bar**5) / 6
        )
    elif R_bar < 0.85:
        kappa = (
            -0.4
            + 1.39 * R_bar
            + 0.43 / (1 - R_bar)
        )
    else:
        denom = (
            R_bar**3
            - 4 * R_bar**2
            + 3 * R_bar
        )

        kappa = (
            1 / denom
            if denom != 0
            else 100
        )

    return mu, min(kappa, 100), R_bar

def rayleigh_p_value_corrected(weights, R_bar):
    W = np.sum(weights)
    sum_w2 = np.sum(weights**2)

    if sum_w2 == 0:
        return None, None, None

    N_eff = (
        W**2 / sum_w2
    )

    Z = N_eff * R_bar**2

    if N_eff < 50:
        p_value = (
            np.exp(-Z)
            * (
                1
                + (2 * Z - Z**2)
                / (4 * N_eff)
                - (
                    24 * Z
                    - 132 * Z**2
                    + 76 * Z**3
                    - 9 * Z**4
                )
                / (288 * N_eff**2)
            )
        )
    else:
        p_value = np.exp(-Z)

    return (
        Z,
        float(np.clip(p_value, 0, 1)),
        N_eff,
    )

def process_cell(sub_df, alpha=2.0):
    tx = sub_df["x_location"].values
    ty = sub_df["y_location"].values

    if len(tx) < 5:
        return None

    cx = sub_df["global_x"].iloc[0]
    cy = sub_df["global_y"].iloc[0]

    dx = tx - cx
    dy = ty - cy

    r = np.sqrt(
        dx**2 + dy**2
    )

    theta = np.arctan2(
        dy,
        dx,
    )

    boundary_xy = parse_boundary(
        sub_df[
            "cell_boundary_global"
        ].iloc[0]
    )

    if (
        boundary_xy is None
        or len(boundary_xy) < 10
    ):
        return None

    R_theta = ray_polygon_intersection(
        cx,
        cy,
        theta,
        boundary_xy,
    )

    R_theta[R_theta <= 0] = np.nan

    rho = np.clip(
        r / R_theta,
        0,
        1,
    )

    rho = np.nan_to_num(
        rho,
        nan=0.0,
    )

    weights = rho**alpha

    if np.sum(weights) == 0:
        return None

    mu, kappa, R_bar = (
        fit_von_mises_weighted(
            theta,
            weights,
        )
    )

    if mu is None:
        return None

    Z, p_value, N_eff = (
        rayleigh_p_value_corrected(
            weights,
            R_bar,
        )
    )

    score = R_bar

    is_polarized = (
        p_value is not None
        and p_value < 0.05
        and score > 0.5
    )

    return {
        "cell_uid": str(
            sub_df["cell_uid"].iloc[0]
        ),
        "direction_rad": mu,
        "direction_deg": np.degrees(mu),
        "kappa": kappa,
        "R_bar": R_bar,
        "score": score,
        "Z": Z,
        "p_value": p_value,
        "is_polarized": is_polarized,
        "N_eff": N_eff,
        "n_transcripts": len(tx),
    }

# =========================================================
# RUN PIPELINE
# =========================================================
def run_pipeline(parquet_path, output_path):
    df = pd.read_parquet(
        parquet_path
    )

    required_columns = [
        "cell_uid",
        "x_location",
        "y_location",
        "global_x",
        "global_y",
        "cell_boundary_global",
    ]

    missing = [
        c
        for c in required_columns
        if c not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    if df.empty:
        raise ValueError(
            f"Input parquet is empty: {parquet_path}"
        )

    results = []

    for _, sub in df.groupby(
        "cell_uid",
        sort=False,
    ):
        res = process_cell(sub)

        if res is not None:
            results.append(res)

    result_df = pd.DataFrame(
        results
    )

    result_df.to_parquet(
        output_path,
        index=False,
    )

    if not output_path.exists():
        raise RuntimeError(
            f"Output was not created: {output_path}"
        )

    return result_df

# =========================================================
# LOAD MANIFEST
# =========================================================
def load_manifest(manifest_path):
    manifest_path = Path(
        manifest_path
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    manifest = pd.read_csv(
        manifest_path,
        sep="\t",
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
            f"Manifest missing required columns: "
            f"{sorted(missing)}"
        )

    manifest = manifest[
        ["sample_id", "path"]
    ].copy()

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

    manifest = manifest[
        (manifest["sample_id"] != "")
        & (manifest["path"] != "")
        & (manifest["sample_id"] != "nan")
        & (manifest["path"] != "nan")
    ].reset_index(drop=True)

    if manifest.empty:
        raise ValueError(
            "Manifest contains no valid entries"
        )

    if manifest["sample_id"].duplicated().any():
        duplicates = manifest.loc[
            manifest["sample_id"].duplicated(),
            "sample_id",
        ].tolist()

        raise ValueError(
            f"Duplicate sample_id values in manifest: "
            f"{duplicates}"
        )

    for path in manifest["path"]:
        if not Path(path).is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {path}"
            )

    return manifest

# =========================================================
# MAIN
# =========================================================
def main(
    manifest_path,
    array_index,
):
    if array_index < 1:
        raise ValueError(
            "--array_index must be >= 1"
        )

    manifest = load_manifest(
        manifest_path
    )

    job_idx = array_index - 1

    if job_idx >= len(manifest):
        raise IndexError(
            f"Array index {array_index} exceeds "
            f"manifest entries ({len(manifest)})"
        )

    sample_id = str(
        manifest.iloc[job_idx]["sample_id"]
    )

    dataset_path = Path(
        str(manifest.iloc[job_idx]["path"])
    )

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset path for '{sample_id}' "
            f"does not exist: {dataset_path}"
        )

    input_file = (
        dataset_path / "math.parquet"
    )

    output_file = (
        dataset_path
        / "cell_directions.parquet"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Missing input file: {input_file}"
        )

    if output_file.exists():
        return

    run_pipeline(
        input_file,
        output_file,
    )

# =========================================================
# ARGUMENT PARSER
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate transcript spatial polarization for each cell.")
    parser.add_argument("--manifest", type=Path, required=True, help="TSV manifest containing sample_id and path columns.")
    parser.add_argument("--array_index", type=int, required=True, help="1-based LSF array index, typically $LSB_JOBINDEX.")
    args = parser.parse_args()
    main(
        manifest_path=args.manifest,
        array_index=args.array_index,
    )