#!/usr/bin/env python3
"""Generate depth contour GeoJSON for NIGHT DEPTH JAPAN from GMRT grids.
Sources (existing successful assets / live GMRT GridServer):
- Wakasa detailed: goals/night-depth-v1-0/hidden_files/mission/gmrt_region.tif
  extent lon 135.15-136.348353909465, lat 35.280445623342175-36.12 (from base_grid.npz)
- Japan coarse: fresh GMRT GridServer geotiff (auto-downsampled), tiepoint from TIFF tags.
Contours = matplotlib marching squares on elevation (sea: elev<0), levels are depths (m).
Simplification: Douglas-Peucker. Output: contours_japan.geojson, contours_wakasa.geojson
"""
import json, math
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def dp(points, tol):
    """Douglas-Peucker on Nx2 array, returns kept points."""
    if len(points) <= 2:
        return points
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        p0, p1 = points[a], points[b]
        d = p1 - p0
        L = math.hypot(d[0], d[1])
        seg = points[a + 1:b]
        if L == 0:
            dists = np.hypot(seg[:, 0] - p0[0], seg[:, 1] - p0[1])
        else:
            dists = np.abs((seg[:, 0] - p0[0]) * d[1] - (seg[:, 1] - p0[1]) * d[0]) / L
        i = int(np.argmax(dists))
        if dists[i] > tol:
            idx = a + 1 + i
            keep[idx] = True
            stack.append((a, idx)); stack.append((idx, b))
    return points[keep]

def contours(elev, lons, lats, levels, tol, min_pts=4):
    """elev: 2D array rows = lat descending (image order). Returns features list."""
    lat_asc = lats[::-1]
    z = elev[::-1, :]  # now rows ascending lat
    fig = plt.figure()
    order = sorted(range(len(levels)), key=lambda i: -levels[i])  # ascending elevation
    elev_levels = [-float(levels[i]) for i in order]
    cs = plt.contour(lons, lat_asc, z, levels=elev_levels)
    feats = []
    for li, segs in enumerate(cs.allsegs):
        depth = levels[order[li]]
        for seg in segs:
            if len(seg) < min_pts:
                continue
            s = dp(seg, tol)
            if len(s) < 2:
                continue
            coords = [[round(float(x), 5), round(float(y), 5)] for x, y in s]
            feats.append({"type": "Feature",
                          "properties": {"depth": depth},
                          "geometry": {"type": "LineString", "coordinates": coords}})
    plt.close(fig)
    return feats

# --- Japan coarse ---
im = Image.open("/tmp/gmrt_japan.tif")
a = np.array(im).astype(np.float64)
tie = im.tag_v2.get(33922)
scale = im.tag_v2.get(33550)
lon0, lat_top = float(tie[3]), float(tie[4])
if scale:
    dlon, dlat = float(scale[0]), float(scale[1])
else:
    dlon, dlat = 13.13 / a.shape[1], 15.03 / a.shape[0]
lons = lon0 + (np.arange(a.shape[1]) + 0.5) * dlon
lats = lat_top - (np.arange(a.shape[0]) + 0.5) * dlat
print("japan grid", a.shape, "dlon/dlat", dlon, dlat, "lon", lons[0], lons[-1], "lat", lats[-1], lats[0])
fj = contours(a, lons, lats, [50, 100, 200, 500, 1000, 2000, 4000], tol=0.01)
json.dump({"type": "FeatureCollection", "features": fj},
          open("/home/hatch/workspace/night-depth-japan/contours_japan.geojson", "w"))
print("japan features", len(fj))

# --- Wakasa detailed (existing GMRT region asset) ---
im2 = Image.open("/home/hatch/workspace/goals/night-depth-v1-0/hidden_files/mission/gmrt_region.tif")
b = np.array(im2).astype(np.float64)
LON0, LON1 = 135.15, 136.348353909465
LAT0, LAT_TOP = 35.280445623342175, 36.12
step = 2  # ~100m effective
b2 = b[::step, ::step]
dlon = (LON1 - LON0) / b.shape[1] * step
dlat = (LAT_TOP - LAT0) / b.shape[0] * step
lons2 = LON0 + (np.arange(b2.shape[1]) + 0.5) * dlon
lats2 = LAT_TOP - (np.arange(b2.shape[0]) + 0.5) * dlat
print("wakasa grid", b2.shape, "dlon/dlat", dlon, dlat)
fw = contours(b2, lons2, lats2, [2, 5, 10, 20, 30, 50, 100, 200], tol=0.0008)
json.dump({"type": "FeatureCollection", "features": fw},
          open("/home/hatch/workspace/night-depth-japan/contours_wakasa.geojson", "w"))
print("wakasa features", len(fw))
