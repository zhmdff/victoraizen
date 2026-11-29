from dataclasses import dataclass


@dataclass
class Params:
    # quantization / cleanup (pixel units are AFTER upscaling unless noted)
    colors: int = 3
    scale: float = 4.0
    blur: float = 1.5
    halo: float = 3.0            # px in ORIGINAL image
    label_smooth: float = 2.0
    min_area: int = 100
    close_gaps: int = 15
    merge_de: float = 28.0
    merge_area: int = 3000
    # curve fitting
    smooth: float = 2.0          # border smoothing sigma
    snap_tol: float = 0.04       # snap near-ellipses to perfect ones (0 = off)
    corner_thr: float = 35.0     # turning angle (deg) that counts as a corner
    corner_win: int = 10
    line_tol: float = 3.0        # wobble allowed for an edge to become a straight line
    curve_tol: float = 4.0       # max distance a Bezier may stray from the border
    # output
    seam: float = 0.6            # same-color stroke (viewBox px) hiding anti-alias seams
    removebg: bool = False
    transparent: bool = False
    debug: bool = False
