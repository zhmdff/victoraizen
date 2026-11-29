"""Stage 2: label map -> region map (every connected shape gets its own id; 0 = background)."""
import cv2
import numpy as np


def clean_mask(mask, min_area):
    m = mask.astype(np.uint8) * 255
    m = cv2.medianBlur(m, 5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            m[cc == i] = 0
    return m > 0


def build_components(labels, bg, min_area):
    """Split each color into its connected shapes. Far-apart letters become
    separate regions; touching shapes of different colors become neighbors."""
    H, W = labels.shape
    comp_map = np.zeros((H, W), np.int32)
    comps = []
    for i in np.unique(labels):
        if i == bg:
            continue
        mask = clean_mask(labels == i, min_area)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for j in range(1, n):
            area = int(stats[j, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comps.append({"color": int(i), "area": area})
            comp_map[cc == j] = len(comps)
    # foreground pixels that lost their shape in cleanup join the nearest shape
    missing = (labels != bg) & (comp_map == 0)
    if comps and missing.any():
        src = (comp_map == 0).astype(np.uint8)
        _, ids = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(ids.max() + 1, np.int32)
        known = comp_map > 0
        lut[ids[known]] = comp_map[known]
        comp_map[missing] = lut[ids[missing]]
    return comp_map, comps


def compact(comp_map, comps):
    """Re-number shapes 1..n and refresh their areas."""
    ids = np.unique(comp_map[comp_map > 0])
    lut = np.zeros(int(comp_map.max()) + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1)
    out = lut[comp_map]
    areas = np.bincount(out.ravel(), minlength=len(ids) + 1)
    new = []
    for k, old in enumerate(ids, start=1):
        c = dict(comps[int(old) - 1])
        c["area"] = int(areas[k])
        new.append(c)
    return out, new


def close_bg_gaps(comp_map, d):
    """Background slivers thinner than d px squeezed between two shapes are not
    real features: give them to the neighboring shapes."""
    if d < 3:
        return comp_map
    bgm = (comp_map == 0).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    thin = ((bgm > 0) & (cv2.morphologyEx(bgm, cv2.MORPH_OPEN, ker) == 0)).astype(np.uint8)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    H, W = comp_map.shape
    ring_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fill = np.zeros((H, W), bool)
    for j in range(1, n):
        x, y, w, h = (stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP],
                      stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT])
        x0, y0, x1, y1 = max(0, x - 4), max(0, y - 4), min(W, x + w + 4), min(H, y + h + 4)
        comp = (cc[y0:y1, x0:x1] == j).astype(np.uint8)
        ring = (cv2.dilate(comp, ring_ker) > 0) & (comp == 0)
        ids = set(np.unique(comp_map[y0:y1, x0:x1][ring]).tolist()) - {0}
        if len(ids) >= 2:
            fill[y0:y1, x0:x1] |= comp > 0
    if not fill.any():
        return comp_map
    src = fill | (comp_map == 0)
    _, ids_ = cv2.distanceTransformWithLabels(
        src.astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(ids_.max() + 1, np.int32)
    known = comp_map > 0
    lut[ids_[known]] = comp_map[known]
    out = comp_map.copy()
    out[fill] = lut[ids_[fill]]
    return out


def merge_insignificant(comp_map, comps, centers, de_thr, small_area):
    """Small shapes whose color is almost the same as a bigger neighbor are
    shading noise / blur leftovers: merge them into that neighbor."""
    if de_thr <= 0 or not comps:
        return comp_map, comps
    cnt = {}
    for a, b in ((comp_map[:, :-1], comp_map[:, 1:]), (comp_map[:-1, :], comp_map[1:, :])):
        d = a != b
        if not d.any():
            continue
        u, c = np.unique(np.stack([a[d], b[d]], 1), axis=0, return_counts=True)
        for (x, y), k in zip(u, c):
            cnt.setdefault(int(x), {})
            cnt[int(x)][int(y)] = cnt[int(x)].get(int(y), 0) + int(k)
            cnt.setdefault(int(y), {})
            cnt[int(y)][int(x)] = cnt[int(y)].get(int(x), 0) + int(k)
    target = {}
    for cid in sorted(range(1, len(comps) + 1), key=lambda k: comps[k - 1]["area"]):
        if comps[cid - 1]["area"] >= small_area:
            continue
        best, best_n = None, 0
        for n, k in cnt.get(cid, {}).items():
            if n <= 0 or comps[n - 1]["area"] <= comps[cid - 1]["area"]:
                continue
            de = np.linalg.norm(centers[comps[cid - 1]["color"]] - centers[comps[n - 1]["color"]])
            if de < de_thr and k > best_n:
                best, best_n = n, k
        if best is not None:
            target[cid] = best
    if not target:
        return comp_map, comps
    lut = np.arange(len(comps) + 1, dtype=np.int32)
    for cid, t in target.items():
        while t in target:
            t = target[t]
        lut[cid] = t
    return compact(lut[comp_map], comps)
