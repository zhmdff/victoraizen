#!/usr/bin/env python3
"""
Blurry logo -> crisp SVG with at most N colors.

Install:
    pip install opencv-python numpy scikit-learn

Usage:
    python vectorize_logo.py input.png output.svg
    python vectorize_logo.py input.jpg out.svg --colors 3 --scale 3 --blur 1.5
    python vectorize_logo.py input.png out.svg --removebg   # transparent background
    python vectorize_logo.py input.png out.svg --png out.png --png-width 2000
    python vectorize_logo.py input.png out.svg --debug      # also saves debug PNGs

Tracer: built-in OpenCV tracer by default (no extra dependency).
Optional: pip install potracer, then add --tracer potrace
"""
import argparse
import os
import re

import cv2
import numpy as np
from sklearn.cluster import KMeans


# ----------------------------------------------------------------- loading
def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # composite transparency onto white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        img = (rgb * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    return img


# ------------------------------------------------------------ quantization
def quantize(img_bgr, k, blur_sigma):
    """Return (labels HxW, palette BGR kx3, background cluster index)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    h, w = lab.shape[:2]
    pixels = lab.reshape(-1, 3).astype(np.float32)

    rng = np.random.default_rng(0)
    idx = rng.choice(len(pixels), size=min(60000, len(pixels)), replace=False)
    km = KMeans(n_clusters=k, n_init=5, random_state=0).fit(pixels[idx])
    centers = km.cluster_centers_.astype(np.float32)

    # Blurring the distance maps puts edges at the midpoint of the blur and
    # smooths the boundaries between colors.
    dists = np.stack(
        [np.linalg.norm(pixels - c, axis=1).reshape(h, w) for c in centers], axis=2
    )
    if blur_sigma > 0:
        dists = cv2.GaussianBlur(dists, (0, 0), blur_sigma)
    labels = np.argmin(dists, axis=2)

    palette = cv2.cvtColor(
        np.clip(centers, 0, 255).astype(np.uint8).reshape(1, -1, 3), cv2.COLOR_LAB2BGR
    ).reshape(-1, 3).astype(int)
    for i, c in enumerate(palette):
        if c.min() > 235:
            palette[i] = (255, 255, 255)
        elif c.max() < 20:
            palette[i] = (0, 0, 0)

    # Background = cluster that dominates the image border
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    bg = int(np.bincount(border, minlength=k).argmax())
    return labels, palette, bg, centers


def _is_blend(h, a, b, centers):
    """Is color h (roughly) a mix of colors a and b? i.e. does it sit on the
    line between them in Lab space. That is what blur between two shapes makes."""
    ca, cb, ch = centers[a], centers[b], centers[h]
    d = cb - ca
    L2 = float(d @ d)
    if L2 < 1e-6:
        return False
    t = float((ch - ca) @ d) / L2
    perp = np.linalg.norm(ch - (ca + t * d))
    return 0.08 < t < 0.92 and perp < 0.35 * np.sqrt(L2)


def remove_halos(labels, bg, diameter, centers):
    """Blur between two shapes creates thin rings/strips that k-means labels as
    an 'in-between' color. A thin region is removed only if it is sandwiched
    between two other colors AND its own color is a blend of those two. Real thin
    features (ear tips, thin strokes) are kept. Removed pixels take the label of
    the nearest surviving region."""
    if diameter < 3:
        return labels
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    ring_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    out = labels.copy()
    unknown = np.zeros(labels.shape, bool)
    H, W = labels.shape
    for i in np.unique(labels):
        m = (labels == i).astype(np.uint8)
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        thin = ((m > 0) & (opened == 0)).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
        for j in range(1, n):
            x, y, w, h = (stats[j, cv2.CC_STAT_LEFT], stats[j, cv2.CC_STAT_TOP],
                          stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT])
            x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(W, x + w + 6), min(H, y + h + 6)
            comp = (cc[y0:y1, x0:x1] == j).astype(np.uint8)
            ring = (cv2.dilate(comp, ring_ker) > 0) & (comp == 0)
            vals, cnts = np.unique(labels[y0:y1, x0:x1][ring], return_counts=True)
            keep = vals != i
            vals, cnts = vals[keep], cnts[keep]
            if len(vals) < 2:
                continue
            order = np.argsort(-cnts)
            a, b = int(vals[order[0]]), int(vals[order[1]])
            if cnts[order[1]] < 0.2 * cnts.sum():
                continue
            if _is_blend(int(i), a, b, centers):
                unknown[y0:y1, x0:x1] |= comp > 0
    if not unknown.any() or unknown.all():
        return labels
    src = unknown.astype(np.uint8)  # zeros = known pixels (seeds)
    _, lab_ids = cv2.distanceTransformWithLabels(
        src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros(lab_ids.max() + 1, labels.dtype)
    known = ~unknown
    lut[lab_ids[known]] = labels[known]
    out[unknown] = lut[lab_ids[unknown]]
    return out


def smooth_labels(labels, k, sigma):
    """Blur each color's membership map and re-pick the winner per pixel.
    Removes jitter along boundaries (ragged circles) while keeping a clean
    partition (every pixel still belongs to exactly one color)."""
    if sigma <= 0:
        return labels
    stack = np.stack(
        [cv2.GaussianBlur((labels == i).astype(np.float32), (0, 0), sigma) for i in range(k)],
        axis=2,
    )
    return stack.argmax(axis=2)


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


# ----------------------------------------------------------------- tracing
def _smooth_closed(pts, sigma):
    """Gaussian-smooth a closed contour (N,2) to remove pixel staircase."""
    n = len(pts)
    if sigma <= 0 or n < 8:
        return pts
    r = int(max(1, round(sigma * 3)))
    xs = np.arange(-r, r + 1)
    ker = np.exp(-(xs ** 2) / (2 * sigma ** 2))
    ker /= ker.sum()
    pad = np.concatenate([pts[-r:], pts, pts[:r]]) if n > r else pts
    out = np.stack(
        [np.convolve(pad[:, 0], ker, mode="valid"), np.convolve(pad[:, 1], ker, mode="valid")],
        axis=1,
    )
    return out[:n] if len(out) >= n else pts


def _contour_to_path(pts, corner_deg):
    """Polygon (N,2) -> closed SVG path: Catmull-Rom curves, sharp at corners."""
    n = len(pts)
    if n < 3:
        return ""
    # which vertices are sharp corners?
    sharp = np.zeros(n, bool)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = b - a, c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cosang = np.clip(np.dot(v1, v2) / (l1 * l2), -1, 1)
        if np.degrees(np.arccos(cosang)) > corner_deg:
            sharp[i] = True

    def tangent(i):
        if sharp[i]:
            return np.zeros(2)
        t = (pts[(i + 1) % n] - pts[i - 1]) / 6.0
        # cap handle length so uneven point spacing can't cause overshoot spikes
        lim = 0.4 * min(np.linalg.norm(pts[i] - pts[i - 1]), np.linalg.norm(pts[(i + 1) % n] - pts[i]))
        mag = np.linalg.norm(t)
        return t * (lim / mag) if mag > lim > 0 else t

    d = [f"M{pts[0][0]:.2f},{pts[0][1]:.2f}"]
    for i in range(n):
        j = (i + 1) % n
        c1 = pts[i] + tangent(i)
        c2 = pts[j] - tangent(j)
        d.append(
            f"C{c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {pts[j][0]:.2f},{pts[j][1]:.2f}"
        )
    d.append("Z")
    return "".join(d)


def _ellipse_path(cx, cy, rx, ry, th):
    """Closed path of an exact ellipse made of 4 cubic Beziers."""
    k = 0.5522847498
    ct, st = np.cos(th), np.sin(th)

    def P(x, y):
        return cx + x * ct - y * st, cy + x * st + y * ct

    quarters = [
        ((rx, 0), (rx, k * ry), (k * rx, ry), (0, ry)),
        ((0, ry), (-k * rx, ry), (-rx, k * ry), (-rx, 0)),
        ((-rx, 0), (-rx, -k * ry), (-k * rx, -ry), (0, -ry)),
        ((0, -ry), (k * rx, -ry), (rx, -k * ry), (rx, 0)),
    ]
    x0, y0 = P(*quarters[0][0])
    d = [f"M{x0:.2f},{y0:.2f}"]
    for _, c1, c2, e in quarters:
        a, b, c = P(*c1), P(*c2), P(*e)
        d.append(f"C{a[0]:.2f},{a[1]:.2f} {b[0]:.2f},{b[1]:.2f} {c[0]:.2f},{c[1]:.2f}")
    d.append("Z")
    return "".join(d)


def try_snap_ellipse(c, tol):
    """If contour c is (nearly) a full circle/ellipse, return a perfect one."""
    if tol <= 0 or len(c) < 20:
        return None
    pts = c[:, 0, :].astype(np.float64)
    (cx, cy), (MA, ma), ang = cv2.fitEllipse(c)
    rx, ry = MA / 2.0, ma / 2.0
    if min(rx, ry) < 4:
        return None
    th = np.radians(ang)
    ct, st = np.cos(th), np.sin(th)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    u = (dx * ct + dy * st) / rx
    v = (-dx * st + dy * ct) / ry
    dev = np.abs(np.hypot(u, v) - 1.0)
    if dev.mean() > tol or dev.max() > 3 * tol:
        return None
    # must wrap all the way around (rejects half-circles, arcs, pills)
    hist = np.histogram(np.arctan2(v, u), bins=12, range=(-np.pi, np.pi))[0]
    if (hist == 0).any():
        return None
    if abs(rx - ry) / max(rx, ry) < 0.08:  # close enough -> true circle
        rx = ry = (rx + ry) / 2.0
        th = 0.0
    return _ellipse_path(cx, cy, rx, ry, th)


# ------------------------------------------------- geometric reconstruction
def _detect_corners(ps, w, thr):
    """Indices of sharp-ish corners on a smoothed closed contour."""
    n = len(ps)
    if n < 4 * w or thr <= 0:
        return []
    idx = np.arange(n)
    a = ps - ps[idx - w]
    b = ps[(idx + w) % n] - ps
    cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    cand = ang > thr
    if not cand.any() or cand.all():
        return []
    start = int(np.argmin(cand))  # first non-candidate index -> runs never wrap
    corners, run = [], []
    for i in ((idx + start) % n):
        if cand[i]:
            run.append(i)
        else:
            if run:
                corners.append(max(run, key=lambda j: ang[j]))
                run = []
    if run:
        corners.append(max(run, key=lambda j: ang[j]))
    return sorted(corners)


def _fit_line(P):
    m = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - m, full_matrices=False)
    return m, vt[0]


def _corner_points(ps, corners, z, L):
    """Sharpen blur-rounded corners: intersect lines fitted on both sides."""
    n, m = len(ps), len(corners)
    Q = []
    for k, c in enumerate(corners):
        gap_b = (c - corners[k - 1]) % n or n
        gap_a = (corners[(k + 1) % m] - c) % n or n
        lb, la = min(L, gap_b // 2 - z), min(L, gap_a // 2 - z)
        q = ps[c]
        if lb >= 6 and la >= 6:
            before = ps[[(c - z - j) % n for j in range(lb)]]
            after = ps[[(c + z + j) % n for j in range(la)]]
            m1, d1 = _fit_line(before)
            m2, d2 = _fit_line(after)
            A = np.array([d1, -d2]).T
            if abs(np.linalg.det(A)) > 0.34:  # lines not (nearly) parallel
                t = np.linalg.solve(A, m2 - m1)
                cand = m1 + t[0] * d1
                if np.linalg.norm(cand - ps[c]) < 3 * z:
                    q = cand
        Q.append(q)
    return Q


def _fit_arc(Q0, Q1, pts, rel_tol=0.02):
    """Circular arc (as cubic Beziers) from Q0 to Q1 if pts lie on a circle."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    sol = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
    cx, cy = sol[0], sol[1]
    R2 = sol[2] + cx * cx + cy * cy
    if not np.isfinite(R2) or R2 < 9:
        return None
    R = np.sqrt(R2)
    res = np.abs(np.hypot(x - cx, y - cy) - R)
    tol = rel_tol * R + 0.4
    if res.mean() > tol or res.max() > 3 * tol:
        return None
    ang = np.unwrap(np.arctan2(y - cy, x - cx))
    sgn = 1.0 if ang[-1] >= ang[0] else -1.0
    a0 = np.arctan2(Q0[1] - cy, Q0[0] - cx)
    a1 = np.arctan2(Q1[1] - cy, Q1[0] - cx)
    delta = (a1 - a0) % (2 * np.pi) if sgn > 0 else -((a0 - a1) % (2 * np.pi))
    if abs(delta) > 1.95 * np.pi or abs(delta) < 1e-3:
        return None
    n = max(1, int(np.ceil(abs(delta) / (np.pi / 2) - 1e-9)))
    pieces = []
    for j in range(n):
        t0, t1 = a0 + delta * j / n, a0 + delta * (j + 1) / n
        p0 = Q0 if j == 0 else np.array([cx + R * np.cos(t0), cy + R * np.sin(t0)])
        p1 = Q1 if j == n - 1 else np.array([cx + R * np.cos(t1), cy + R * np.sin(t1)])
        k = 4.0 / 3.0 * np.tan((t1 - t0) / 4.0)
        c1 = p0 + k * R * np.array([-np.sin(t0), np.cos(t0)])
        c2 = p1 - k * R * np.array([-np.sin(t1), np.cos(t1)])
        pieces.append(("C", c1, c2, p1))
    return pieces


def _catmull_open(P):
    n = len(P)

    def tan(i):
        if i == 0 or i == n - 1:
            return np.zeros(2)
        t = (P[i + 1] - P[i - 1]) / 6.0
        lim = 0.4 * min(np.linalg.norm(P[i] - P[i - 1]), np.linalg.norm(P[i + 1] - P[i]))
        mag = np.linalg.norm(t)
        return t * (lim / mag) if mag > lim > 0 else t

    return [("C", P[i] + tan(i), P[i + 1] - tan(i + 1), P[i + 1]) for i in range(n - 1)]


def _segment_pieces(Q0, Q1, pts, simplify, line_tol):
    if len(pts) < 4:
        return [("L", Q1)]
    d = Q1 - Q0
    ln = np.linalg.norm(d)
    if ln > 1e-6:
        nrm = np.array([-d[1], d[0]]) / ln
        if np.abs((pts - Q0) @ nrm).max() <= line_tol:
            return [("L", Q1)]
    arc = _fit_arc(Q0, Q1, pts)
    if arc:
        return arc
    poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), simplify, False)[:, 0, :]
    return _catmull_open(np.vstack([Q0, poly.astype(np.float64), Q1]))


def trace_contour_geometric(c, smooth, simplify, win, thr, line_tol):
    """Corner-aware tracing: sharp corners, exact straight edges, true circular
    arcs. Returns an SVG path string, or None if the contour has no corners."""
    pts = c[:, 0, :].astype(np.float64)
    ps = _smooth_closed(pts, smooth)
    n = len(ps)
    corners = _detect_corners(ps, win, thr)
    if not corners:
        return None
    z = win
    Q = _corner_points(ps, corners, z, 2 * win)
    m = len(corners)
    d = [f"M{Q[0][0]:.2f},{Q[0][1]:.2f}"]
    for k in range(m):
        c0, c1 = corners[k], corners[(k + 1) % m]
        gap = (c1 - c0) % n or n
        cnt = gap - 2 * z + 1
        seg = ps[[(c0 + z + j) % n for j in range(cnt)]] if cnt > 0 else np.zeros((0, 2))
        for pc in _segment_pieces(Q[k], Q[(k + 1) % m], seg, simplify, line_tol):
            if pc[0] == "L":
                d.append(f"L{pc[1][0]:.2f},{pc[1][1]:.2f}")
            else:
                _, a, b, e = pc
                d.append(f"C{a[0]:.2f},{a[1]:.2f} {b[0]:.2f},{b[1]:.2f} {e[0]:.2f},{e[1]:.2f}")
    d.append("Z")
    return "".join(d)


def _path_error(path, pts):
    """Mean distance (px) between a candidate path and the real contour,
    measured as area of disagreement divided by perimeter."""
    polys = _parse_path(path)
    if not polys:
        return 1e9
    allp = np.vstack(polys + [pts])
    x0, y0 = np.floor(allp.min(0)).astype(int) - 2
    x1, y1 = np.ceil(allp.max(0)).astype(int) + 3
    w, h = int(x1 - x0), int(y1 - y0)
    if w * h > 8e7:
        return 0.0
    A = np.zeros((h, w), np.uint8)
    for poly in polys:
        tmp = np.zeros((h, w), np.uint8)
        cv2.fillPoly(tmp, [np.round((poly - [x0, y0]) * 16).astype(np.int32)], 1, shift=4)
        A ^= tmp
    B = np.zeros((h, w), np.uint8)
    cv2.fillPoly(B, [np.round((pts - [x0, y0]) * 16).astype(np.int32)], 1, shift=4)
    perim = cv2.arcLength(pts.astype(np.float32).reshape(-1, 1, 2), True)
    return float((A != B).sum()) / max(perim, 1.0)


def smooth_path(c, smooth, simplify, corner_deg):
    pts = _smooth_closed(c[:, 0, :].astype(np.float64), smooth)
    poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), simplify, True)
    return _contour_to_path(poly[:, 0, :].astype(np.float64), corner_deg)


def best_contour_path(c, smooth, simplify, corner_deg, snap_tol, geo_opts, fit_tol):
    """Analyze one outline and pick the simplest model that really fits it:
    exact ellipse -> corners + straight edges + circular arcs -> smooth curve.
    Every candidate is rasterized and checked against the real outline, so a
    wrong guess is rejected instead of distorting the shape."""
    pts = c[:, 0, :].astype(np.float64)
    e = try_snap_ellipse(c, snap_tol)
    if e and _path_error(e, pts) <= 3 * fit_tol:
        return e, "ellipse"
    if geo_opts:
        g = trace_contour_geometric(c, smooth, simplify, *geo_opts)
        if g and _path_error(g, pts) <= fit_tol:
            return g, "geometric"
    return smooth_path(c, smooth, simplify, corner_deg), "smooth"


def trace_cv(mask, min_area, smooth, simplify, corner_deg, snap_tol=0.04, geo_opts=None,
             fit_tol=2.0, log=None, offset=(0, 0)):
    m = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE, offset=offset)
    parts = []
    for c in contours:
        if abs(cv2.contourArea(c)) < min_area or len(c) < 5:
            continue
        d, model = best_contour_path(c, smooth, simplify, corner_deg, snap_tol, geo_opts, fit_tol)
        if log is not None:
            log.append(model)
        if d:
            parts.append(d)
    return "".join(parts)


def trace_potrace(mask, min_area, alphamax):
    import potrace  # optional dependency

    bm = potrace.Bitmap(mask.astype(np.uint8))
    plist = bm.trace(
        turdsize=max(1, min_area // 4),
        turnpolicy=potrace.POTRACE_TURNPOLICY_MINORITY,
        alphamax=alphamax,
        opticurve=True,
        opttolerance=0.4,
    )
    parts = []
    for curve in plist:
        s = curve.start_point
        parts.append(f"M{s.x:.2f},{s.y:.2f}")
        for seg in curve.segments:
            e = seg.end_point
            if seg.is_corner:
                parts.append(f"L{seg.c.x:.2f},{seg.c.y:.2f}L{e.x:.2f},{e.y:.2f}")
            else:
                parts.append(
                    f"C{seg.c1.x:.2f},{seg.c1.y:.2f} {seg.c2.x:.2f},{seg.c2.y:.2f} {e.x:.2f},{e.y:.2f}"
                )
        parts.append("Z")
    return "".join(parts)


def hex_color(bgr):
    b, g, r = (int(x) for x in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------- PNG export
def _parse_path(d):
    """Parse our absolute M/L/C/Z path strings into polylines (list of (N,2))."""
    toks = re.findall(r"[MLCZ]|-?\d+\.?\d*(?:e-?\d+)?", d)
    polys, cur, i, cmd, pos = [], [], 0, None, np.zeros(2)
    while i < len(toks):
        t = toks[i]
        if t in "MLCZ":
            cmd = t
            i += 1
            if t == "Z":
                if cur:
                    polys.append(np.array(cur))
                cur = []
                continue
        if cmd == "M":
            if cur:
                polys.append(np.array(cur))
            pos = np.array([float(toks[i]), float(toks[i + 1])])
            cur = [pos]
            i += 2
            cmd = "L"
        elif cmd == "L":
            pos = np.array([float(toks[i]), float(toks[i + 1])])
            cur.append(pos)
            i += 2
        elif cmd == "C":
            c1 = np.array([float(toks[i]), float(toks[i + 1])])
            c2 = np.array([float(toks[i + 2]), float(toks[i + 3])])
            e = np.array([float(toks[i + 4]), float(toks[i + 5])])
            for tt in np.linspace(0, 1, 41)[1:]:
                cur.append(
                    (1 - tt) ** 3 * pos + 3 * (1 - tt) ** 2 * tt * c1
                    + 3 * (1 - tt) * tt ** 2 * c2 + tt ** 3 * e
                )
            pos = e
            i += 6
        else:
            i += 1
    if cur:
        polys.append(np.array(cur))
    return polys


def render_png(layers, bg_bgr, vb_w, vb_h, out_w, out_h, path):
    """Rasterize the vector layers at any resolution (antialiased, optional alpha)."""
    ss = 4 if max(out_w, out_h) <= 2000 else (2 if max(out_w, out_h) <= 6000 else 1)
    big_w, big_h = out_w * ss, out_h * ss
    sx, sy = big_w / vb_w, big_h / vb_h

    if bg_bgr is None:
        alpha = np.zeros((out_h, out_w), np.float32)
        prem = np.zeros((out_h, out_w, 3), np.float32)
    else:
        alpha = np.ones((out_h, out_w), np.float32)
        prem = np.tile(np.array(bg_bgr, np.float32), (out_h, out_w, 1))

    for _, color_hex, d in layers:
        cov = np.zeros((big_h, big_w), np.uint8)
        for poly in _parse_path(d):  # XOR = even-odd fill, so holes stay holes
            tmp = np.zeros((big_h, big_w), np.uint8)
            q = np.round(poly * [sx, sy] * 16).astype(np.int32)
            cv2.fillPoly(tmp, [q], 1, lineType=cv2.LINE_8, shift=4)
            cov ^= tmp
        cov_f = cv2.resize(cov.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_AREA) \
            if ss > 1 else cov.astype(np.float32)
        r, g, b = (int(color_hex[i:i + 2], 16) for i in (1, 3, 5))
        col = np.array([b, g, r], np.float32)
        prem = prem * (1 - cov_f[..., None]) + col * cov_f[..., None]
        alpha = alpha * (1 - cov_f) + cov_f

    rgb = np.where(alpha[..., None] > 1e-6, prem / np.maximum(alpha[..., None], 1e-6), 0)
    out = np.dstack([np.clip(rgb, 0, 255), np.clip(alpha * 255, 0, 255)]).astype(np.uint8)
    if bg_bgr is not None:
        out = out[:, :, :3]
    cv2.imwrite(path, out)


# -------------------------------------------------------------------- main
# --------------------------------------------- shape analysis / stacking order
MODEL_RANK = {"ellipse": 0, "geometric": 1, "smooth": 2}


def build_components(labels, bg, min_area):
    """Split the color map into individual shapes (connected components)."""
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
    # foreground pixels that lost their shape (cleanup gaps) join the nearest shape
    missing = (labels != bg) & (comp_map == 0)
    if comps and missing.any():
        src = (comp_map == 0).astype(np.uint8)
        _, ids = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(ids.max() + 1, np.int32)
        known = comp_map > 0
        lut[ids[known]] = comp_map[known]
        comp_map[missing] = lut[ids[missing]]
    return comp_map, comps


def neighbor_sets(comp_map):
    """Which shapes touch which (0 = background)."""
    nb = {}
    for a, b in ((comp_map[:, :-1], comp_map[:, 1:]), (comp_map[:-1, :], comp_map[1:, :])):
        diff = a != b
        if not diff.any():
            continue
        for x, y in np.unique(np.stack([a[diff], b[diff]], 1), axis=0):
            nb.setdefault(int(x), set()).add(int(y))
            nb.setdefault(int(y), set()).add(int(x))
    return nb


def stacking_order(comps, nb, ranks):
    """Decide which shape lies on top of which, from the shapes themselves:
    - a shape completely enclosed by another sits on top of it;
    - otherwise the shape with the simpler outline (exact ellipse < straight
      edges + arcs < freeform) is the one that cuts the other, so it is on top;
    - ties: the bigger shape is underneath.
    Returns z index per component id (higher = drawn later / on top)."""
    n = len(comps)
    above_of = {i: set() for i in range(1, n + 1)}  # i -> shapes that must be drawn after i
    for a in range(1, n + 1):
        for b in nb.get(a, ()):
            if b <= a:
                continue
            if nb[b] == {a}:
                top = b
            elif nb[a] == {b}:
                top = a
            elif ranks[a] != ranks[b]:
                top = a if ranks[a] < ranks[b] else b
            else:
                top = a if comps[a - 1]["area"] < comps[b - 1]["area"] else b
            bottom = b if top == a else a
            above_of[bottom].add(top)
    indeg = {i: 0 for i in above_of}
    for i, tops in above_of.items():
        for t in tops:
            indeg[t] += 1
    z, order = {}, []
    remaining = set(above_of)
    while remaining:
        ready = [i for i in remaining if indeg[i] == 0] or list(remaining)  # cycle: break by area
        i = max(ready, key=lambda k: comps[k - 1]["area"])
        remaining.discard(i)
        z[i] = len(order)
        order.append(i)
        for t in above_of[i]:
            indeg[t] -= 1
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--colors", type=int, default=3, help="max colors incl. background (2-3)")
    ap.add_argument("--scale", type=float, default=3.0, help="upscale factor before tracing")
    ap.add_argument("--blur", type=float, default=1.5, help="edge smoothing sigma (px after upscale)")
    ap.add_argument("--halo", type=float, default=3.0, help="remove blur-ring artifacts thinner than this (px in ORIGINAL image); 0 = off")
    ap.add_argument("--min-area", type=int, default=40, help="drop specks smaller than this (px after upscale)")
    ap.add_argument("--smooth", type=float, default=2.0, help="contour smoothing sigma (cv tracer)")
    ap.add_argument("--simplify", type=float, default=1.2, help="polygon simplify tolerance (cv tracer)")
    ap.add_argument("--corner", type=float, default=55.0, help="angle (deg) above which a vertex stays a sharp corner")
    ap.add_argument("--tracer", choices=["cv", "potrace"], default="cv")
    ap.add_argument("--label-smooth", type=float, default=2.0, help="smooth color boundaries (sigma px after upscale); 0 = off")
    ap.add_argument("--snap-tol", type=float, default=0.04, help="snap near-circles/ellipses to perfect ones; max allowed deviation (0 = off, 0.08 = more aggressive)")
    ap.add_argument("--png", default=None, help="also export a PNG to this path")
    ap.add_argument("--png-width", type=int, default=None, help="PNG width in px (height follows aspect ratio)")
    ap.add_argument("--png-height", type=int, default=None, help="PNG height in px (width follows aspect ratio)")
    ap.add_argument("--corner-thr", type=float, default=35.0, help="turning angle (deg) that counts as a corner for geometric tracing; 0 = off")
    ap.add_argument("--corner-win", type=int, default=10, help="corner detection window (px after upscale); raise for very blurry inputs")
    ap.add_argument("--line-tol", type=float, default=1.5, help="max wobble (px) for an edge to be snapped to a straight line")
    ap.add_argument("--fit-tol", type=float, default=2.0, help="max average error (px after upscale) before a geometric guess is rejected")
    ap.add_argument("--overlap", type=int, default=4, help="how far (px) lower layers extend under upper ones to avoid gaps")
    ap.add_argument("--removebg", action="store_true", help="remove the background (transparent SVG); --colors then counts logo colors only")
    ap.add_argument("--transparent", action="store_true", help="don't draw the background color")
    ap.add_argument("--debug", action="store_true", help="save label map + per-layer masks as PNGs")
    args = ap.parse_args()

    img = load_image(args.input)
    oh, ow = img.shape[:2]

    img = cv2.resize(img, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=7)
    h, w = img.shape[:2]

    n_clusters = max(2, args.colors) + (1 if args.removebg else 0)
    labels, palette, bg, centers = quantize(img, n_clusters, args.blur)

    halo_d = int(round(args.halo * args.scale * 2)) | 1 if args.halo > 0 else 0
    labels = remove_halos(labels, bg, halo_d, centers)
    labels = smooth_labels(labels, len(palette), args.label_smooth)
    transparent = args.transparent or args.removebg

    base = os.path.splitext(args.output)[0]
    if args.debug:
        cv2.imwrite(base + "_debug_labels.png", palette.astype(np.uint8)[labels])

    geo_opts = (args.corner_win, args.corner_thr, args.line_tol) if args.corner_thr > 0 else None

    # 1. individual shapes
    comp_map, comps = build_components(labels, bg, args.min_area)
    from scipy import ndimage
    boxes = ndimage.find_objects(comp_map)
    nb = neighbor_sets(comp_map)
    H, W = comp_map.shape
    pad = max(args.overlap, 2) + 4

    def crop_of(cid):
        sy, sx = boxes[cid - 1]
        return (max(0, sx.start - pad), max(0, sy.start - pad),
                min(W, sx.stop + pad), min(H, sy.stop + pad))

    # 2. analyze every shape's own outline -> simplest model that fits
    ranks, models = {}, {}
    for cid in range(1, len(comps) + 1):
        x0, y0, x1, y1 = crop_of(cid)
        m = (comp_map[y0:y1, x0:x1] == cid).astype(np.uint8) * 255
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x0, y0))
        cs = [c for c in cs if len(c) >= 5]
        if not cs:
            ranks[cid], models[cid] = 2, "smooth"
            continue
        c = max(cs, key=cv2.contourArea)
        _, model = best_contour_path(c, args.smooth, args.simplify, args.corner,
                                     args.snap_tol, geo_opts, args.fit_tol)
        ranks[cid], models[cid] = MODEL_RANK[model], model

    # 3. stacking order from the shapes themselves
    z = stacking_order(comps, nb, ranks)

    # 4. trace each shape; it extends slightly UNDER the shapes on top of it
    traced = []
    rk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.overlap + 1, 2 * args.overlap + 1))
    for cid in sorted(z, key=lambda k: z[k]):
        x0, y0, x1, y1 = crop_of(cid)
        sub = comp_map[y0:y1, x0:x1]
        union = sub == cid
        tops = [t for t in nb.get(cid, ()) if t > 0 and z[t] > z[cid]]
        if tops and args.overlap > 0:
            union = union | ((cv2.dilate(union.astype(np.uint8), rk) > 0) & np.isin(sub, tops))
        model_log = []
        if args.tracer == "potrace":
            full = np.zeros((H, W), bool)
            full[y0:y1, x0:x1] = union
            d = trace_potrace(full, args.min_area, 1.0)
        else:
            d = trace_cv(union, args.min_area, args.smooth, args.simplify, args.corner,
                         args.snap_tol, geo_opts, args.fit_tol, model_log, offset=(x0, y0))
        if args.debug:
            print(f"z={z[cid]:2d} shape#{cid} {hex_color(palette[comps[cid-1]['color']])} "
                  f"area={comps[cid-1]['area']} own-model={models[cid]} traced={model_log}")
        if d:
            traced.append((comps[cid - 1]["area"], hex_color(palette[comps[cid - 1]["color"]]), d))
    layers = traced

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{ow}" height="{oh}">'
    ]
    if not transparent:
        svg.append(f'<rect width="{w}" height="{h}" fill="{hex_color(palette[bg])}"/>')
    for _, color, d in layers:
        svg.append(f'<path d="{d}" fill="{color}" fill-rule="evenodd"/>')
    svg.append("</svg>")

    with open(args.output, "w") as f:
        f.write("\n".join(svg))

    if args.png:
        if args.png_width:
            out_w, out_h = args.png_width, max(1, round(args.png_width * h / w))
        elif args.png_height:
            out_h, out_w = args.png_height, max(1, round(args.png_height * w / h))
        else:
            out_w, out_h = w, h
        render_png(layers, None if transparent else palette[bg], w, h, out_w, out_h, args.png)
        print(f"Wrote {args.png} ({out_w}x{out_h}{', transparent' if transparent else ''})")

    used = [hex_color(palette[bg])] + [c for _, c, _ in layers]
    print(f"Wrote {args.output} | colors: {', '.join(used)} | layers drawn: {len(layers)}")


if __name__ == "__main__":
    main()