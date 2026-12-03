#!/usr/bin/env python3
"""Priority-strip contours (San'in-Hokuriku, ~200m GMRT grid) + de-dup coast file."""
import json, math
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

def tile_contours(path, levels, tol):
    im = Image.open(path)
    a = np.array(im).astype(np.float64)
    tie = im.tag_v2.get(33922); scale = im.tag_v2.get(33550)
    lon0, lat_top = float(tie[3]), float(tie[4])
    dlon, dlat = float(scale[0]), float(scale[1])
    lons = lon0 + (np.arange(a.shape[1]) + 0.5) * dlon
    lats = lat_top - (np.arange(a.shape[0]) + 0.5) * dlat
    fig = plt.figure()
    order = sorted(range(len(levels)), key=lambda i: -levels[i])
    cs = plt.contour(lons, lats[::-1], a[::-1, :], levels=[-float(levels[i]) for i in order])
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
    print(path, a.shape, "feats", len(feats))
    return feats

tiles = json.load(open("/tmp/tiles/tiles.json"))
allf = []
for t in tiles:
    allf += tile_contours(t["file"], [5, 10, 20, 30, 50, 100, 200], tol=0.0012)
json.dump({"type": "FeatureCollection", "features": allf},
          open("/home/hatch/workspace/night-depth-japan/contours_priority.geojson", "w"))
print("priority total", len(allf))

# Remove coarse coast lines whose centre falls inside a priority tile (they are superseded)
coast = json.load(open("/home/hatch/workspace/night-depth-japan/contours_coast.geojson"))
boxes = [t["bbox"] for t in tiles]
def inside(cx, cy):
    return any(w + 0.02 <= cx <= e - 0.02 and s + 0.02 <= cy <= n - 0.02 for w, s, e, n in boxes)
kept = []
for f in coast["features"]:
    cs = f["geometry"]["coordinates"]
    cx = sum(c[0] for c in cs) / len(cs); cy = sum(c[1] for c in cs) / len(cs)
    if not inside(cx, cy):
        kept.append(f)
json.dump({"type": "FeatureCollection", "features": kept},
          open("/home/hatch/workspace/night-depth-japan/contours_coast.geojson", "w"))
print("coast kept", len(kept), "of", len(coast["features"]))
