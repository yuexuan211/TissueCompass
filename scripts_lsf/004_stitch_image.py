#!/usr/bin/env python
import argparse,re,warnings
from pathlib import Path
import numpy as np,pandas as pd
warnings.filterwarnings("default")

def parse_coords(fov):
    m=re.search(r"y(\d+)_x(\d+)",fov)
    if m is None: raise ValueError(f"Could not parse y/x coordinates from FOV name: {fov}")
    return int(m.group(2)),int(m.group(1))

def shift_boundary(coords,dx,dy):
    return None if coords is None else [(x+dx,y+dy) for x,y in coords]

def stitch_cells(res_dir,files,tile_size,margin):
    cl,bl=[],[]; valid_fovs=set()
    for f in files:
        prefix=f.name.replace("_cells.parquet","")
        b=res_dir/f"{prefix}_cell_boundaries.parquet"
        fov=re.sub(r"^boost_dapi_","",prefix)
        if not b.exists():
            print(f"[SKIP] {fov}: missing cell boundary (likely no cells)",flush=True)
            continue
        c=pd.read_parquet(f); bd=pd.read_parquet(b)
        c["fov"]=fov; bd["fov"]=fov; cl.append(c); bl.append(bd); valid_fovs.add(fov)
    if not cl: raise RuntimeError("No valid cell tiles found.")
    cells=pd.concat(cl,ignore_index=True); bounds=pd.concat(bl,ignore_index=True)
    req={"cell_id","centroid_x","centroid_y"}-set(cells.columns)
    if req: raise ValueError(f"Cell parquet files are missing columns: {sorted(req)}")
    if "cell_id" not in bounds or "cell_boundary" not in bounds: raise ValueError("Cell boundary files are missing required columns.")
    cells=cells.rename(columns={"centroid_x":"cell_centroid_x","centroid_y":"cell_centroid_y"})
    cells["cell_id"]=cells["cell_id"].astype(int); bounds["cell_id"]=bounds["cell_id"].astype(int)
    cells["cell_uid"]=cells["fov"]+"_"+cells["cell_id"].astype(str)
    bounds["cell_uid"]=bounds["fov"]+"_"+bounds["cell_id"].astype(str)
    cells=cells.merge(bounds[["cell_uid","cell_boundary"]],on="cell_uid",how="left")
    if cells["cell_boundary"].isna().any(): raise RuntimeError(f"{cells['cell_boundary'].isna().sum()} cells are missing cell boundaries.")
    xy=cells["fov"].apply(parse_coords); cells["x_offset"]=[z[0] for z in xy]; cells["y_offset"]=[z[1] for z in xy]
    cells["global_x"]=cells["cell_centroid_x"]+cells["x_offset"]; cells["global_y"]=cells["cell_centroid_y"]+cells["y_offset"]
    cells["cell_boundary_global"]=cells.apply(lambda r:shift_boundary(r["cell_boundary"],r["x_offset"],r["y_offset"]),axis=1)
    x,y=cells["cell_centroid_x"],cells["cell_centroid_y"]
    return cells[(x>margin)&(x<tile_size-margin)&(y>margin)&(y<tile_size-margin)].copy(),valid_fovs

def stitch_nuclei(res_dir,files,tile_size,margin,valid_fovs):
    nl,bl=[],[]
    for f in files:
        prefix=f.name.replace("_nuclei.parquet",""); fov=re.sub(r"^boost_dapi_","",prefix)
        if fov not in valid_fovs:
            print(f"[SKIP] {fov}: excluded because cell boundary is missing",flush=True); continue
        b=res_dir/f"{prefix}_nucleus_boundaries.parquet"
        if not b.exists():
            print(f"[SKIP] {fov}: missing nucleus boundary",flush=True); continue
        n=pd.read_parquet(f); bd=pd.read_parquet(b); n["fov"]=fov; bd["fov"]=fov; nl.append(n); bl.append(bd)
    if not nl: raise RuntimeError("No valid nucleus tiles found.")
    nuclei=pd.concat(nl,ignore_index=True); bounds=pd.concat(bl,ignore_index=True)
    req={"nucleus_id","centroid_x","centroid_y"}-set(nuclei.columns)
    if req: raise ValueError(f"Nucleus parquet files are missing columns: {sorted(req)}")
    if "nucleus_id" not in bounds or "nucleus_boundary" not in bounds: raise ValueError("Nucleus boundary files are missing required columns.")
    nuclei["nucleus_id"]=nuclei["nucleus_id"].astype(int); bounds["nucleus_id"]=bounds["nucleus_id"].astype(int)
    nuclei["nucleus_uid"]=nuclei["fov"]+"_"+nuclei["nucleus_id"].astype(str); bounds["nucleus_uid"]=bounds["fov"]+"_"+bounds["nucleus_id"].astype(str)
    nuclei=nuclei.merge(bounds[["nucleus_uid","nucleus_boundary"]],on="nucleus_uid",how="left")
    if nuclei["nucleus_boundary"].isna().any(): raise RuntimeError(f"{nuclei['nucleus_boundary'].isna().sum()} nuclei are missing nucleus boundaries.")
    xy=nuclei["fov"].apply(parse_coords); nuclei["x_offset"]=[z[0] for z in xy]; nuclei["y_offset"]=[z[1] for z in xy]
    nuclei["global_x"]=nuclei["centroid_x"]+nuclei["x_offset"]; nuclei["global_y"]=nuclei["centroid_y"]+nuclei["y_offset"]
    nuclei["nucleus_boundary_global"]=nuclei.apply(lambda r:shift_boundary(r["nucleus_boundary"],r["x_offset"],r["y_offset"]),axis=1)
    x,y=nuclei["centroid_x"],nuclei["centroid_y"]
    return nuclei[(x>margin)&(x<tile_size-margin)&(y>margin)&(y<tile_size-margin)].copy()

def load_manifest(p):
    p=Path(p)
    if not p.exists(): raise FileNotFoundError(f"Manifest does not exist: {p}")
    m=pd.read_csv(p,sep="\t")
    miss={"sample_id","path"}-set(m.columns)
    if miss: raise ValueError(f"Manifest missing required columns: {sorted(miss)}")
    m=m[["sample_id","path"]].copy(); m["sample_id"]=m["sample_id"].astype(str).str.strip(); m["path"]=m["path"].astype(str).str.strip()
    m=m[(m["sample_id"]!="")&(m["path"]!="")&(m["sample_id"]!="nan")&(m["path"]!="nan")].reset_index(drop=True)
    if m.empty: raise ValueError("Manifest contains no valid entries.")
    if m["sample_id"].duplicated().any(): raise ValueError(f"Duplicate sample_id values: {m.loc[m['sample_id'].duplicated(),'sample_id'].tolist()}")
    for p in m["path"]:
        if not Path(p).is_dir(): raise FileNotFoundError(f"Dataset directory does not exist: {p}")
    return m

def main(manifest_path,array_index,tile_size,overlap):
    if array_index<1 or tile_size<=0 or overlap<0 or overlap>=tile_size: raise ValueError("Invalid array_index, tile_size, or overlap.")
    m=load_manifest(manifest_path); i=array_index-1
    if i>=len(m): raise IndexError(f"Array index {array_index} exceeds manifest entries ({len(m)})")
    sample,path=m.iloc[i]["sample_id"],Path(m.iloc[i]["path"]); r=path/"mesmer_results"
    if not r.is_dir(): raise FileNotFoundError(f"mesmer_results not found for {sample}: {r}")
    co=path/"stitched_cells.parquet"; no=path/"stitched_nuclei.parquet"
    if co.exists() and no.exists(): return
    cf=sorted(r.glob("*_cells.parquet")); nf=sorted(r.glob("*_nuclei.parquet"))
    if not cf: raise FileNotFoundError(f"No cell parquet files found for {sample} in {r}")
    if not nf: raise FileNotFoundError(f"No nucleus parquet files found for {sample} in {r}")
    cells,valid=stitch_cells(r,cf,tile_size,overlap//2); nuclei=stitch_nuclei(r,nf,tile_size,overlap//2,valid)
    cells.to_parquet(co,index=False); nuclei.to_parquet(no,index=False)
    print(f"[DONE] {sample}: {len(cells)} cells, {len(nuclei)} nuclei, {len(valid)} valid FOVs",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--manifest",type=Path,required=True); p.add_argument("--array_index",type=int,required=True)
    p.add_argument("--tile_size",type=int,default=1024); p.add_argument("--overlap",type=int,default=100)
    a=p.parse_args(); main(a.manifest,a.array_index,a.tile_size,a.overlap)