"""Stage 4: fit each shared border ONCE: ellipse / corners + straight edges + arcs / smooth Beziers."""
import numpy as np

from .curves import (detect_corners, detect_corners_open, fit_arc, fit_cubic, fit_open,
                     smooth_closed, smooth_open, try_snap_ellipse, unit)


def _piece(P, line_tol, curve_tol):
    """One stretch between two corners -> straight line, circular arc or Bezier(s)."""
    Q0, Q1 = P[0], P[-1]
    if len(P) < 4:
        return [("L", Q1)]
    d = Q1 - Q0
    ln = np.linalg.norm(d)
    if ln > 1e-6:
        nrm = np.array([-d[1], d[0]]) / ln
        if np.abs((P - Q0) @ nrm).max() <= line_tol:
            return [("L", Q1)]
    if len(P) >= 8:
        arc = fit_arc(Q0, Q1, P)
        if arc:
            return arc
    return fit_open(P, curve_tol)


def fit_chain(pts, closed, p):
    """pts: (N,2) lattice points. Returns (start_point, segments).
    Open chains keep both end points fixed (they are shared junctions)."""
    n = len(pts)
    if closed:
        if n < 8:
            return pts[0], [("L", q) for q in pts[1:]]
        snap = try_snap_ellipse(pts.reshape(-1, 1, 2).astype(np.float32), p.snap_tol)
        if snap:
            return snap
        ps = smooth_closed(pts, p.smooth)
        corners = detect_corners(ps, p.corner_win, p.corner_thr)
        if not corners:  # smooth outline: one start point, tangent kept continuous
            t = unit(ps[5 % n] - ps[-5 % n])
            ring = np.vstack([ps, ps[:1]])
            segs = [("C", b[1], b[2], b[3]) for b in fit_cubic(ring, t, -t, p.curve_tol)]
            return ps[0], segs
        c0 = corners[0]
        ps = np.roll(ps, -c0, axis=0)
        breaks = [(c - c0) % n for c in corners] + [n]
        ps = np.vstack([ps, ps[:1]])
    else:
        if n < 3:
            return pts[0], [("L", pts[-1])]
        ps = smooth_open(pts, p.smooth)
        breaks = [0] + detect_corners_open(ps, p.corner_win, p.corner_thr) + [len(ps) - 1]

    segs = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b > a:
            segs += _piece(ps[a:b + 1], p.line_tol, p.curve_tol)
    return ps[0], segs
