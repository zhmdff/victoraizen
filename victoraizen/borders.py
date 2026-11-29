"""Stage 3: region map -> shared borders.

Every unit edge between two pixels with different region ids is a piece of a
border. Edges are joined into CHAINS that run from junction to junction
(junction = lattice point where 3+ border edges meet), or around an isolated
shape. Each chain separates exactly two regions (left / right of its
direction) and is stored ONCE, so both neighbors later use the identical curve:
no gaps, no overlaps, no stacking order needed.
"""
from collections import defaultdict, namedtuple

import numpy as np

Chain = namedtuple("Chain", "pts closed sv ev left right")


def _sides(L, p, q):
    """(left, right) region ids when walking p -> q along one lattice edge (y points down)."""
    (x0, y0), (x1, y1) = p, q
    if y0 == y1:  # horizontal edge: pixels above / below
        x = min(x0, x1)
        top, bot = L[y0 - 1, x], L[y0, x]
        return (top, bot) if x1 > x0 else (bot, top)
    y = min(y0, y1)  # vertical edge: pixels west / east
    west, east = L[y, x0 - 1], L[y, x0]
    return (east, west) if y1 > y0 else (west, east)


def extract_chains(comp_map):
    L = np.pad(comp_map, 1)  # pad with background so every shape is closed
    Hp, Wp = L.shape
    stride = Wp + 1

    hi, hj = np.nonzero(L[1:, :] != L[:-1, :])
    hu = (hi + 1) * stride + hj
    hv = hu + 1
    vi, vj = np.nonzero(L[:, 1:] != L[:, :-1])
    vu = vi * stride + vj + 1
    vv = vu + stride
    U = np.concatenate([hu, vu]).tolist()
    V = np.concatenate([hv, vv]).tolist()
    E = len(U)
    if E == 0:
        return []

    adj = defaultdict(list)
    for e in range(E):
        adj[U[e]].append((e, V[e]))
        adj[V[e]].append((e, U[e]))
    deg = {v: len(a) for v, a in adj.items()}
    visited = bytearray(E)

    def walk(start, e, nxt):
        path = [start]
        edge, cur = e, nxt
        while True:
            visited[edge] = 1
            path.append(cur)
            if deg[cur] != 2 or cur == start:
                return path
            for e2, n2 in adj[cur]:
                if e2 != edge:
                    edge, cur = e2, n2
                    break

    def to_xy(vid):
        return (vid % stride, vid // stride)

    chains = []

    def add(path, closed):
        xy = [to_xy(v) for v in path]
        left, right = _sides(L, xy[0], xy[1])
        pts = np.array(xy[:-1] if closed else xy, dtype=np.float64) - 1.0  # undo padding
        chains.append(Chain(pts, closed, path[0], path[-1], int(left), int(right)))

    for v in [v for v, d in deg.items() if d != 2]:
        for e, nxt in adj[v]:
            if not visited[e]:
                add(walk(v, e, nxt), closed=False)
    for e in range(E):  # what is left are loops without any junction
        if not visited[e]:
            add(walk(U[e], e, V[e]), closed=True)
    return chains
