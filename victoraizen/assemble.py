"""Stage 5: rebuild each region's outline from the shared borders, write SVG."""
import numpy as np


def reverse_geometry(start, segs):
    pts = [start] + [s[-1] for s in segs]
    out = []
    for i in range(len(segs) - 1, -1, -1):
        s = segs[i]
        out.append(("L", pts[i]) if s[0] == "L" else ("C", s[2], s[1], pts[i]))
    return pts[-1], out


def _fmt(segs):
    d = []
    for s in segs:
        if s[0] == "L":
            d.append(f"L{s[1][0]:.2f},{s[1][1]:.2f}")
        else:
            _, a, b, e = s
            d.append(f"C{a[0]:.2f},{a[1]:.2f} {b[0]:.2f},{b[1]:.2f} {e[0]:.2f},{e[1]:.2f}")
    return "".join(d)


def region_paths(chains, geos, skip=(0,)):
    """{region id: path string}. A region's outline = the chains that have it on
    their left (reversed when it is on the right), linked end to start.
    The reversed copy is the same curve, so neighbors fit together exactly."""
    table = {}  # region -> {oriented start vertex: [(chain idx, reversed?)]}
    for i, ch in enumerate(chains):
        for r, rev in ((ch.left, False), (ch.right, True)):
            if r not in skip:
                table.setdefault(r, {}).setdefault(ch.ev if rev else ch.sv, []).append((i, rev))

    cache = {}

    def geo(i, rev):
        if (i, rev) not in cache:
            start, segs = geos[i]
            cache[(i, rev)] = reverse_geometry(start, segs) if rev else (start, segs)
        return cache[(i, rev)]

    def end_vertex(i, rev):
        return chains[i].sv if rev else chains[i].ev

    def start_vertex(i, rev):
        return chains[i].ev if rev else chains[i].sv

    out = {}
    for r, starts in table.items():
        used, parts = set(), []
        for lst in starts.values():
            for first in lst:
                if first in used:
                    continue
                used.add(first)
                seq, end = [first], end_vertex(*first)
                while end != start_vertex(*first):
                    nxt = next((c for c in starts.get(end, []) if c not in used), None)
                    if nxt is None:
                        break
                    used.add(nxt)
                    seq.append(nxt)
                    end = end_vertex(*nxt)
                s0 = geo(*seq[0])[0]
                body = "".join(_fmt(geo(*c)[1]) for c in seq)
                parts.append(f"M{s0[0]:.2f},{s0[1]:.2f}{body}Z")
        out[r] = "".join(parts)
    return out


def write_svg(path, layers, bg_hex, w, h, ow, oh, transparent):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{ow}" height="{oh}">']
    if not transparent:
        svg.append(f'<rect width="{w}" height="{h}" fill="{bg_hex}"/>')
    for _, color, d, sw in layers:
        stroke = f' stroke="{color}" stroke-width="{sw:.2f}" stroke-linejoin="round"' if sw > 0 else ""
        svg.append(f'<path d="{d}" fill="{color}" fill-rule="evenodd"{stroke}/>')
    svg.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(svg))
