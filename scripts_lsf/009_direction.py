#!/usr/bin/env python3
import argparse
import ast
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import j0, j1
from numpy.polynomial.legendre import leggauss

_GL_X, _GL_W = leggauss(16)
_U_CANDIDATES = (50., 100., 200., 400., 800., 1600.)
_U_MAX, _TAIL_TOL, _Z_CHECK = 2000., 1e-6, 3.3
_BOUND_GRID = np.geomspace(5., 1e7, 400)
COLS = ['cell_uid', 'direction_rad', 'direction_deg', 'R_bar', 'score', 'Z', 'p_value', 'directionally_biased', 'n_transcripts']

def parse_boundary(boundary):
    if boundary is None: return None
    if isinstance(boundary, str):
        try: boundary = ast.literal_eval(boundary)
        except (ValueError, SyntaxError): return None
    try:
        a = np.asarray(boundary)
        if a.dtype == object: a = np.vstack(a)
        a = a.astype(float)
        return a if a.ndim == 2 and a.shape[1] == 2 and len(a) >= 10 and np.isfinite(a).all() else None
    except (TypeError, ValueError): return None

def ray_polygon_intersection(cx, cy, theta, boundary):
    p = boundary - [cx, cy]
    x1, y1 = p.T
    dx, dy = (np.roll(p, -1, axis=0) - p).T
    out = np.zeros(len(theta), dtype=float)
    fallback = np.max(np.hypot(x1, y1))
    for i, a in enumerate(theta):
        rx, ry = np.cos(a), np.sin(a)
        den = rx*dy - ry*dx
        ok = np.abs(den) > 1e-8
        if not ok.any(): continue
        t = np.full(len(den), np.nan)
        u = np.full(len(den), np.nan)
        np.divide(x1*dy-y1*dx, den, out=t, where=ok)
        np.divide(x1*ry-y1*rx, den, out=u, where=ok)
        valid = ok & (t > 0) & (u >= 0) & (u <= 1)
        out[i] = np.min(t[valid]) if valid.any() else fallback
    return out

def _bracket_root_below(z, l4, l6):
    q = l4*l4
    a4 = q/32
    a3 = l6/9 - 12*q/32
    a2 = -l4/4 - 6*l6/9 + 36*q/32
    a1 = l4/2 + 6*l6/9 - 24*q/32
    comp = np.zeros((2, 4, 4))
    comp[:, 1, 0] = comp[:, 2, 1] = comp[:, 3, 2] = 1
    comp[0, 0, :] = [-a3/a4, -a2/a4, -a1/a4, -1/a4]
    comp[1, 0, :] = [(4*a4-a3)/a4, (3*a3-a2)/a4, (2*a2-a1)/a4, (a1-1)/a4]
    roots = np.linalg.eigvals(comp).ravel()
    real = roots[np.abs(roots.imag) <= 1e-9*(1+np.abs(roots.real))].real
    return bool(np.any((real > 0) & (real <= z)))

def _integration_range(w, r):
    u = _BOUND_GRID
    log_b = np.log(1.05) + 0.5*np.log(2*r/(np.pi*u))
    n_decaying = np.zeros_like(u)
    for wi in w:
        t = 0.5*np.log(2/(np.pi*wi*u))
        log_b += np.minimum(t, 0)
        n_decaying += t < 0
    b = np.exp(log_b)
    a = 0.5*(1+n_decaying[-1])
    if a <= 1: return _U_MAX
    far = b[-1]*u[-1]/(a-1)
    tail = np.append(np.cumsum((b[:-1]*np.diff(u))[::-1])[::-1], 0) + far
    for U in _U_CANDIDATES:
        k = np.searchsorted(u, U, side='right')-1
        if k >= 0 and tail[k] <= _TAIL_TOL: return U
    return _U_MAX

def _p_exact(w, z):
    w = w[w > 0]
    s2 = float(np.dot(w, w))
    neff = float(w.sum())**2/s2
    if z <= 0: return 1.
    if z >= neff*(1-1e-12): return 0.
    if len(w) == 2:
        c = (z-1)*s2/(2*w[0]*w[1])
        return float(np.arccos(np.clip(c, -1, 1))/np.pi)
    w = w/np.sqrt(s2)
    r = np.sqrt(z)
    U = _integration_range(w, r)
    panels = int(np.ceil(U/min(2., 2*np.pi/(r+w.sum()))))
    h = U/panels
    u = (np.arange(panels)[:, None]*h + h*(_GL_X+1)/2).ravel()
    terms = j1(r*u)*np.tile(_GL_W*(h/2), panels)
    for wi in w: terms *= j0(wi*u)
    return float(np.clip(1-r*terms.sum(), 0, 1))

def rayleigh_p_value_weighted(weights, R_bar, method='auto', m4_min=2.):
    w = np.asarray(weights, dtype=float).ravel()
    if not len(w) or not np.isfinite(w).all() or (w < 0).any(): raise ValueError('Invalid weights')
    if not np.isfinite(R_bar) or not 0 <= R_bar <= 1+1e-9: raise ValueError('Invalid R_bar')
    if method not in ('auto', 'exact', 'second_order'): raise ValueError('Invalid method')
    if np.count_nonzero(w) < 2: return None, None, None
    w = w/w.max()
    w2, w4 = w*w, (w*w)**2
    s1, s2 = float(w.sum()), float(w2.sum())
    l4, l6 = float(w4.sum())/s2**2, float((w4*w2).sum())/s2**3
    neff = s1*s1/s2
    z = neff*min(float(R_bar), 1.)**2
    if method == 'exact' or (method == 'auto' and 1/l4 <= m4_min*(1+1e-9)):
        return float(z), _p_exact(w, z), float(neff)
    bracket = (1 + l4*(2*z-z*z)/4 + l6*(6*z-6*z*z+z**3)/9
               + l4*l4*(z**4-12*z**3+36*z*z-24*z)/32)
    p = 0. if bracket <= 0 or (z > _Z_CHECK and _bracket_root_below(z, l4, l6)) else float(np.clip(math.exp(-z)*bracket, 0, 1))
    return float(z), p, float(neff)

def process_cell(sub, alpha=2.):
    if len(sub) < 5: return None
    x, y = sub['x_location'].to_numpy(dtype=float), sub['y_location'].to_numpy(dtype=float)
    cx, cy = float(sub['global_x'].iloc[0]), float(sub['global_y'].iloc[0])
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite([cx, cy]).all()): return None
    boundary = parse_boundary(sub['cell_boundary_global'].iloc[0])
    if boundary is None: return None
    dx, dy = x-cx, y-cy
    theta = np.arctan2(dy, dx)
    R = ray_polygon_intersection(cx, cy, theta, boundary)
    rho = np.divide(np.hypot(dx, dy), R, out=np.zeros_like(R), where=R > 0)
    weights = np.clip(rho, 0, 1)**alpha
    W = weights.sum()
    if W <= 0 or np.count_nonzero(weights) < 2: return None
    C, S = np.sum(weights*np.cos(theta)), np.sum(weights*np.sin(theta))
    mu, R_bar = np.arctan2(S, C), np.hypot(C, S)/W
    Z, p, _ = rayleigh_p_value_weighted(weights, R_bar)
    return {'cell_uid': str(sub['cell_uid'].iloc[0]), 'direction_rad': mu,
            'direction_deg': np.degrees(mu), 'R_bar': R_bar, 'score': R_bar,
            'Z': Z, 'p_value': p, 'directionally_biased': bool(p < 0.05 and R_bar > 0.5),
            'n_transcripts': len(sub)}

def run_pipeline(input_path, output_path):
    df = pd.read_parquet(input_path)
    required = ['cell_uid', 'x_location', 'y_location', 'global_x', 'global_y', 'cell_boundary_global']
    missing = set(required)-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    if df.empty: raise ValueError(f'Empty input: {input_path}')
    results = [r for _, sub in df.groupby('cell_uid', sort=False) if (r := process_cell(sub)) is not None]
    pd.DataFrame(results, columns=COLS).to_parquet(output_path, index=False)
    print(f'{input_path}: {len(results)} cells saved to {output_path}', flush=True)

def main(manifest_path, array_index):
    manifest = pd.read_csv(manifest_path, sep='\t')
    if not {'sample_id', 'path'} <= set(manifest.columns): raise ValueError('Manifest requires sample_id and path')
    manifest = manifest[['sample_id', 'path']].dropna().copy()
    manifest['sample_id'] = manifest['sample_id'].astype(str).str.strip()
    manifest['path'] = manifest['path'].astype(str).str.strip()
    manifest = manifest[(manifest['sample_id'] != '') & (manifest['path'] != '')].reset_index(drop=True)
    if manifest['sample_id'].duplicated().any(): raise ValueError('Duplicate sample_id')
    if not 1 <= array_index <= len(manifest): raise IndexError(f'array_index must be 1..{len(manifest)}')
    for path in manifest['path']:
        if not Path(path).is_dir(): raise FileNotFoundError(path)
    root = Path(manifest.iloc[array_index-1]['path'])
    inp, out = root/'math.parquet', root/'cell_directions_update.parquet'
    if not inp.is_file(): raise FileNotFoundError(inp)
    if out.exists():
        print(f'Skipping existing {out}', flush=True)
        return
    run_pipeline(inp, out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--array_index', type=int, required=True)
    args = parser.parse_args()
    main(args.manifest, args.array_index)