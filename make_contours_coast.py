#!/usr/bin/env python3
"""Nationwide coastal contours (5-200m) from 9 GMRT GridServer blocks.
Also splits previous contours_japan.geojson into deep-only (500-4000m)."""
import json, glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math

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

def block_contours(path, levels, tol):
    im = Image.open(path)
    a = np.array(im).astype(np.float64)
    tie = im.tag_v2.get(33922); scale = im.tag_v2.get(33550)
    lon0, lat_top = float(tie[3]), float(tie[4])
    dlon, dlat = float(scale[0]), float(scale[1])
    lons = lon0 + (np.arange(a.shape[1]) + 0.5) * dlon
    lats = lat_top - (np.arange(a.shape[0]) + 0.5) * dlat
    lat_asc = lats[::-1]; z = a[::-1, :]
    fig = plt.figure()
    order = sorted(range(len(levels)), key=lambda i: -levels[i])
    cs = plt.contour(lons, lat_asc, z, levels=[-float(levels[i]) for i in order])
    feats = []
    for li, segs in enumerate(cs.allsegs):
        depth = levels[order[li]]
        for seg in segs:
            if len(seg) < 4: continue
            s = dp(seg, tol)
            if len(s) < 2: continue
            feats.append({"type": "Feature", "properties": {"depth": depth},
                          "geometry": {"type": "LineString",
                                       "coordinates": [[round(float(x), 5), round(float(y), 5)] for x, y in s]}})
    plt.close(fig)
    print(path, "grid", a.shape, "res(m)", round(dlon * 92000), "feats", len(feats))
    return feats

allf = []
for p in sorted(glob.glob("/tmp/blocks/b_*.tif")):
    allf += block_contours(p, [5, 10, 20, 30, 50, 100, 200], tol=0.0012)
json.dump({"type": "FeatureCollection", "features": allf},
          open("/home/hatch/workspace/night-depth-japan/contours_coast.geojson", "w"))
print("coast total", len(allf))

old = json.load(open("/home/hatch/workspace/night-depth-japan/contours_japan.geojson"))
deep = [f for f in old["features"] if f["properties"]["depth"] >= 500]
json.dump({"type": "FeatureCollection", "features": deep},
          open("/home/hatch/workspace/night-depth-japan/contours_deep.geojson", "w"))
print("deep total", len(deep))
