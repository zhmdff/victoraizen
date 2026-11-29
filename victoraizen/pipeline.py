"""Glue: image -> label map -> regions -> shared borders -> fitted curves -> region paths."""
import cv2

from .assemble import region_paths
from .borders import extract_chains
from .chainfit import fit_chain
from .io_utils import hex_color
from .quantize import quantize, remove_halos, smooth_labels
from .regions import build_components, close_bg_gaps, compact, merge_insignificant


def vectorize(img_bgr, p, debug_base=None):
    oh, ow = img_bgr.shape[:2]
    img = cv2.resize(img_bgr, None, fx=p.scale, fy=p.scale, interpolation=cv2.INTER_CUBIC)
    img = cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=7)
    h, w = img.shape[:2]

    # 1. colors
    k = max(2, p.colors) + (1 if p.removebg else 0)
    labels, palette, bg, centers = quantize(img, k, p.blur)
    halo_d = int(round(p.halo * p.scale * 2)) | 1 if p.halo > 0 else 0
    labels = remove_halos(labels, bg, halo_d, centers)
    labels = smooth_labels(labels, len(palette), p.label_smooth)
    if debug_base:
        cv2.imwrite(debug_base + "_debug_labels.png", palette.astype("uint8")[labels])

    # 2. regions (each separate shape = its own region, 0 = background)
    comp_map, comps = build_components(labels, bg, p.min_area)
    if p.close_gaps > 0:
        comp_map = close_bg_gaps(comp_map, p.close_gaps)
    comp_map, comps = compact(comp_map, comps)
    comp_map, comps = merge_insignificant(comp_map, comps, centers, p.merge_de, p.merge_area)

    # 3. shared borders, each fitted once
    chains = extract_chains(comp_map)
    geos = [fit_chain(c.pts, c.closed, p) for c in chains]
    if debug_base is not None:
        print(f"{len(comps)} regions, {len(chains)} borders "
              f"({sum(c.closed for c in chains)} isolated loops)")

    # 4. each region's outline is built from those borders
    paths = region_paths(chains, geos)
    layers = [(comps[r - 1]["area"], hex_color(palette[comps[r - 1]["color"]]), d, p.seam)
              for r, d in sorted(paths.items())]
    return dict(layers=layers, bg_bgr=palette[bg], bg_hex=hex_color(palette[bg]),
                w=w, h=h, ow=ow, oh=oh, transparent=p.transparent or p.removebg)
