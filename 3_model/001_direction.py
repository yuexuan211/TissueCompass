#!/usr/bin/env python
import sys
import ast
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
warnings.filterwarnings("ignore", category=UserWarning)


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
        arr = np.array(boundary)
    except Exception:
        return None

    if arr.dtype == object:
        try:
            arr = np.vstack(arr)
        except Exception:
            return None

    if arr.ndim != 2 or arr.shape[1] != 2:
        return None

    return arr.astype(float)


def ray_polygon_intersection(
    cx,
    cy,
    theta,
    boundary_xy,
):

    px = boundary_xy[:, 0] - cx
    py = boundary_xy[:, 1] - cy

    x1 = px
    y1 = py

    x2 = np.roll(px, -1)
    y2 = np.roll(py, -1)

    dx_edge = x2 - x1
    dy_edge = y2 - y1

    R_out = np.zeros_like(theta)

    for i, th in enumerate(theta):

        dx_ray = np.cos(th)
        dy_ray = np.sin(th)

        denom = dx_ray * dy_edge - dy_ray * dx_edge

        mask = np.abs(denom) > 1e-8

        if not np.any(mask):
            continue

        t = (x1 * dy_edge - y1 * dx_edge) / denom
        u = (x1 * dy_ray - y1 * dx_ray) / denom

        valid = (t > 0) & (u >= 0) & (u <= 1) & mask

        if np.any(valid):
            R_out[i] = np.min(t[valid])
        else:
            r_b = np.sqrt(px**2 + py**2)
            R_out[i] = np.max(r_b)

    return R_out


def fit_von_mises_weighted(
    theta,
    weights,
):

    W = np.sum(weights)
    if W == 0 or len(theta) < 5:
        return None, None, None

    C = np.sum(weights * np.cos(theta))
    S = np.sum(weights * np.sin(theta))

    mu = np.arctan2(S, C)
    R = np.sqrt(C**2 + S**2)
    R_bar = R / W

    if R_bar < 0.53:
        kappa = 2 * R_bar + R_bar**3 + (5 * R_bar**5) / 6

    elif R_bar < 0.85:
        kappa = -0.4 + 1.39 * R_bar + 0.43 / (1 - R_bar)

    else:
        denom = R_bar**3 - 4 * R_bar**2 + 3 * R_bar
        if denom != 0:
            kappa = 1 / denom
        else:
            kappa = 100

    return (
        mu,
        min(kappa, 100),
        R_bar,
    )


def rayleigh_p_value_corrected(
    weights,
    R_bar,
):

    W = np.sum(weights)
    sum_w2 = np.sum(weights**2)

    if sum_w2 == 0:
        return None, None, None

    N_eff = W**2 / sum_w2
    Z = N_eff * R_bar**2

    if N_eff < 50:

        p_value = np.exp(-Z) * (
            1
            + (2 * Z - Z**2) / (4 * N_eff)
            - (24 * Z - 132 * Z**2 + 76 * Z**3 - 9 * Z**4) / (288 * N_eff**2)
        )
    else:
        p_value = np.exp(-Z)
    return (
        Z,
        float(
            np.clip(
                p_value,
                0,
                1,
            )
        ),
        N_eff,
    )


def process_cell(
    sub_df,
    alpha=2.0,
):

    tx = sub_df["x_location"].values
    ty = sub_df["y_location"].values

    if len(tx) < 5:
        return None

    cx = sub_df["global_x"].iloc[0]
    cy = sub_df["global_y"].iloc[0]

    dx = tx - cx
    dy = ty - cy

    r = np.sqrt(dx**2 + dy**2)
    theta = np.arctan2(
        dy,
        dx,
    )

    boundary_raw = sub_df["cell_boundary_global"].iloc[0]
    boundary_xy = parse_boundary(boundary_raw)

    if boundary_xy is None or len(boundary_xy) < 10:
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

    mu, kappa, R_bar = fit_von_mises_weighted(
        theta,
        weights,
    )

    if mu is None:
        return None

    Z, p_value, N_eff = rayleigh_p_value_corrected(
        weights,
        R_bar,
    )

    score = R_bar
    is_polarized = p_value is not None and p_value < 0.05 and score > 0.5

    return {
        "cell_uid": str(sub_df["cell_uid"].iloc[0]),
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


def run_pipeline(
    parquet_path,
    output_path,
):

    df = pd.read_parquet(parquet_path)

    required_columns = [
        "cell_uid",
        "x_location",
        "y_location",
        "global_x",
        "global_y",
        "cell_boundary_global",
    ]

    missing = [c for c in required_columns if c not in df.columns]

    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    results = []

    for _, sub in tqdm(
        df.groupby("cell_uid"),
        desc="Processing cells",
    ):

        res = process_cell(sub)

        if res is not None:
            results.append(res)


    result_df = pd.DataFrame(results)
    result_df.to_parquet(
        output_path,
        index=False,
    )

    return result_df


# =========================================================
# MAIN
# =========================================================


def main():


    if len(sys.argv) < 2:
        raise ValueError("Usage: " "python polarization.py " "$LSB_JOBINDEX")
    job_idx = int(sys.argv[1]) - 1

    root_dir = Path("/path/to/your/math.parquet")
    gsm_dirs = sorted(
        [d for d in root_dir.iterdir() if (d.is_dir() and d.name.startswith("GSM"))]
    )

    if len(gsm_dirs) == 0:
        raise ValueError("No GSM folders found")

    if job_idx < 0 or job_idx >= len(gsm_dirs):
        raise IndexError(
            f"Job index {job_idx + 1} "
            f"exceeds number of GSM folders "
            f"({len(gsm_dirs)})"
        )

    gsm = gsm_dirs[job_idx]

    # -----------------------------------------------------
    # INPUT / OUTPUT
    # -----------------------------------------------------

    input_file = gsm / "math.parquet"
    output_file = gsm / "cell_directions.parquet"

    if not input_file.exists():
        raise FileNotFoundError(f"Missing input file: " f"{input_file}")

    # -----------------------------------------------------
    # RUN
    # -----------------------------------------------------
    result_df = run_pipeline(
        input_file,
        output_file,
    )



# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":
    main()
