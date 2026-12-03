#!/usr/bin/env python3
"""Nationwide coastal contours V1.3: ~200m GMRT tiles (1.2x0.85 deg), levels 2-200m.
Drops lines centred inside the Wakasa detailed bbox (superseded by ~100m set)."""
import json, math, glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def dp(points, tol):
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

LEVELS = [2, 5, 10, 20, 30, 50, 100, 200]
def tile_contours(path, tol=0.0026):
    im = Image.open(path)
    a = np.array(im).astype(np.float64)
    if np.nanmin(a) >= 0:
        return []  # all land
    tie = im.tag_v2.get(33922); scale = im.tag_v2.get(33550)
    lon0, lat_top = float(tie[3]), float(tie[4])
    dlon, dlat = float(scale[0]), float(scale[1])
    lons = lon0 + (np.arange(a.shape[1]) + 0.5) * dlon
    lats = lat_top - (np.arange(a.shape[0]) + 0.5) * dlat
    fig = plt.figure()
    order = sorted(range(len(LEVELS)), key=lambda i: -LEVELS[i])
    cs = plt.contour(lons, lats[::-1], a[::-1, :], levels=[-float(LEVELS[i]) for i in order])
    feats = []
    for li, segs in enumerate(cs.allsegs):
        depth = LEVELS[order[li]]
        for seg in segs:
            if len(seg) < 4: continue
            s = dp(seg, tol)
            if len(s) < 2: continue
            feats.append({"type": "Feature", "properties": {"depth": depth},
                          "geometry": {"type": "LineString",
                                       "coordinates": [[round(float(x), 5), round(float(y), 5)] for x, y in s]}})
    plt.close(fig)
    return feats

allf = []
files = sorted(glob.glob("/tmp/tiles2/t_*.tif"))
for p in files:
    f = tile_contours(p)
    allf += f
print("raw features", len(allf))

WAK = (135.15, 35.28, 136.35, 36.12)
kept = []
for f in allf:
    cs = f["geometry"]["coordinates"]
    cx = sum(c[0] for c in cs) / len(cs); cy = sum(c[1] for c in cs) / len(cs)
    if WAK[0] + 0.02 <= cx <= WAK[2] - 0.02 and WAK[1] + 0.02 <= cy <= WAK[3] - 0.02:
        continue
    kept.append(f)
json.dump({"type": "FeatureCollection", "features": kept},
          open("/home/hatch/workspace/night-depth-japan/contours_coast2.geojson", "w"))
from collections import Counter
print("kept", len(kept), dict(sorted(Counter(f["properties"]["depth"] for f in kept).items())))
