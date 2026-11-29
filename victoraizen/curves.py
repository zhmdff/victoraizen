"""Low-level geometry: smoothing, corner detection, ellipse / arc / Bezier fitting.
Curve segments everywhere are tuples: ("L", end) or ("C", c1, c2, end)."""
import cv2
import numpy as np


# ---------------------------------------------------------------- smoothing
def _kernel(sigma):
    r = int(max(1, round(sigma * 3)))
    xs = np.arange(-r, r + 1)
    ker = np.exp(-(xs ** 2) / (2 * sigma ** 2))
    return r, ker / ker.sum()


def smooth_closed(pts, sigma):
    n = len(pts)
    if sigma <= 0 or n < 8:
        return pts
    r, ker = _kernel(sigma)
    pad = np.concatenate([pts[-r:], pts, pts[:r]]) if n > r else pts
    out = np.stack(
        [np.convolve(pad[:, 0], ker, mode="valid"), np.convolve(pad[:, 1], ker, mode="valid")],
        axis=1,
    )
    return out[:n] if len(out) >= n else pts


def smooth_open(pts, sigma):
    """Smooth an open chain but keep BOTH end points exactly where they are.
    End points are junctions shared with neighboring shapes, so they must not move.
    (Point-reflection padding makes the smoothed end equal the original end.)"""
    n = len(pts)
    if sigma <= 0 or n < 5:
        return pts
    r, ker = _kernel(sigma)
    r = min(r, n - 1)
    if r < 1:
        return pts
    xs = np.arange(-r, r + 1)
    ker = np.exp(-(xs ** 2) / (2 * sigma ** 2))
    ker /= ker.sum()
    left = 2 * pts[0] - pts[r:0:-1]
    right = 2 * pts[-1] - pts[-2:-r - 2:-1]
    ext = np.vstack([left, pts, right])
    out = np.stack(
        [np.convolve(ext[:, 0], ker, mode="valid"), np.convolve(ext[:, 1], ker, mode="valid")],
        axis=1,
    )
    out[0], out[-1] = pts[0], pts[-1]
    return out


# ------------------------------------------------------------------ corners
def detect_corners(ps, w, thr):
    """Indices of corners on a smoothed CLOSED contour."""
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
    start = int(np.argmin(cand))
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


def detect_corners_open(ps, w, thr):
    """Interior corner indices on a smoothed OPEN chain."""
    n = len(ps)
    if n < 2 * w + 1 or thr <= 0:
        return []
    i = np.arange(w, n - w)
    a = ps[i] - ps[i - w]
    b = ps[i + w] - ps[i]
    cosang = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    full = np.zeros(n)
    full[i] = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    corners, run = [], []
    for j in range(n):
        if full[j] > thr:
            run.append(j)
        elif run:
            corners.append(max(run, key=lambda k: full[k]))
            run = []
    if run:
        corners.append(max(run, key=lambda k: full[k]))
    return corners


# ------------------------------------------------------------------ ellipse
def ellipse_segments(cx, cy, rx, ry, th):
    """Exact ellipse as 4 cubic Beziers -> (start, segments)."""
    k = 0.5522847498
    ct, st = np.cos(th), np.sin(th)

    def P(x, y):
        return np.array([cx + x * ct - y * st, cy + x * st + y * ct])

    quarters = [
        ((rx, 0), (rx, k * ry), (k * rx, ry), (0, ry)),
        ((0, ry), (-k * rx, ry), (-rx, k * ry), (-rx, 0)),
        ((-rx, 0), (-rx, -k * ry), (-k * rx, -ry), (0, -ry)),
        ((0, -ry), (k * rx, -ry), (rx, -k * ry), (rx, 0)),
    ]
    start = P(*quarters[0][0])
    segs = [("C", P(*c1), P(*c2), P(*e)) for _, c1, c2, e in quarters]
    return start, segs


def try_snap_ellipse(c, tol):
    """If closed contour c (N,1,2) is (nearly) a full circle/ellipse, return
    (start, segments) of a perfect one, else None."""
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
    hist = np.histogram(np.arctan2(v, u), bins=12, range=(-np.pi, np.pi))[0]
    if (hist == 0).any():  # must wrap all the way around
        return None
    if abs(rx - ry) / max(rx, ry) < 0.08:
        rx = ry = (rx + ry) / 2.0
        th = 0.0
    return ellipse_segments(cx, cy, rx, ry, th)


# ---------------------------------------------------------------- circle arc
def fit_arc(Q0, Q1, pts, rel_tol=0.02):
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


# ------------------------------------------- least-squares Bezier (Schneider)
def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def bez_eval(b, u):
    u = u[:, None]
    m = 1 - u
    return m ** 3 * b[0] + 3 * m ** 2 * u * b[1] + 3 * m * u ** 2 * b[2] + u ** 3 * b[3]


def _chord_params(d):
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))])
    return dist / dist[-1] if dist[-1] > 0 else np.linspace(0, 1, len(d))


def _gen_bezier(d, u, t1, t2):
    p0, p3 = d[0], d[-1]
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3
    A1, A2 = t1[None, :] * b1[:, None], t2[None, :] * b2[:, None]
    C00, C01, C11 = (A1 * A1).sum(), (A1 * A2).sum(), (A2 * A2).sum()
    tmp = d - (p0[None, :] * (b0 + b1)[:, None] + p3[None, :] * (b2 + b3)[:, None])
    X0, X1 = (A1 * tmp).sum(), (A2 * tmp).sum()
    det = C00 * C11 - C01 * C01
    seg = np.linalg.norm(p3 - p0)
    a1 = a2 = 0.0
    if abs(det) > 1e-12:
        a1, a2 = (X0 * C11 - X1 * C01) / det, (C00 * X1 - C01 * X0) / det
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg:
        a1 = a2 = seg / 3.0
    return np.array([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _reparam(b, d, u):
    q = bez_eval(b, u)
    uu = u[:, None]
    q1 = 3 * (1 - uu) ** 2 * (b[1] - b[0]) + 6 * (1 - uu) * uu * (b[2] - b[1]) + 3 * uu ** 2 * (b[3] - b[2])
    q2 = 6 * (1 - uu) * (b[2] - 2 * b[1] + b[0]) + 6 * uu * (b[3] - 2 * b[2] + b[1])
    num = ((q - d) * q1).sum(1)
    den = (q1 * q1).sum(1) + ((q - d) * q2).sum(1)
    out = u.copy()
    ok = np.abs(den) > 1e-9
    out[ok] = u[ok] - num[ok] / den[ok]
    return np.clip(out, 0.0, 1.0)


def fit_cubic(d, t1, t2, tol):
    """Fewest cubic Beziers that stay within `tol` px of the points."""
    if len(d) == 2:
        dist = np.linalg.norm(d[1] - d[0]) / 3.0
        return [np.array([d[0], d[0] + t1 * dist, d[1] + t2 * dist, d[1]])]
    u = _chord_params(d)
    b = _gen_bezier(d, u, t1, t2)
    err = ((bez_eval(b, u) - d) ** 2).sum(1)
    if err.max() < tol * tol:
        return [b]
    if err.max() < (4 * tol) ** 2:
        for _ in range(10):
            u = _reparam(b, d, u)
            b = _gen_bezier(d, u, t1, t2)
            err = ((bez_eval(b, u) - d) ** 2).sum(1)
            if err.max() < tol * tol:
                return [b]
    sp = int(np.clip(err.argmax(), 1, len(d) - 2))
    tc = unit(d[sp - 1] - d[sp + 1])
    if not tc.any():
        tc = unit(d[sp - 1] - d[sp])
    return fit_cubic(d[:sp + 1], t1, tc, tol) + fit_cubic(d[sp:], -tc, t2, tol)


def fit_open(chain, tol, t1=None, t2=None):
    keep = np.concatenate([[True], np.linalg.norm(np.diff(chain, axis=0), axis=1) > 1e-6])
    chain = chain[keep]
    if len(chain) < 2:
        return []
    k = min(4, len(chain) - 1)
    if t1 is None:
        t1 = unit(chain[k] - chain[0])
    if t2 is None:
        t2 = unit(chain[-1 - k] - chain[-1])
    return [("C", b[1], b[2], b[3]) for b in fit_cubic(chain, t1, t2, tol)]
