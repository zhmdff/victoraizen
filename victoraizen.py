#!/usr/bin/env python3
"""Blurry logo -> crisp SVG/PNG with at most N colors.

    pip install opencv-python numpy scikit-learn

Folders (next to this script):
    inputs/    put your images here
    outputs/   results land here, named after the input file

Usage:
    python vectorize_logo.py                       # pick from inputs/ (newest first), pick format
    python vectorize_logo.py logo.png              # looked up in inputs/ if not found as a path
    python vectorize_logo.py logo.png --format svg # skip the format question
    python vectorize_logo.py logo.png result.svg   # explicit output (extension decides the format)
"""
import argparse
import sys
from pathlib import Path

from victoraizen import Params, vectorize
from victoraizen.assemble import write_svg
from victoraizen.io_utils import load_image
from victoraizen.menu import FORMATS, INPUT_DIR, OUTPUT_DIR, choose_format, choose_inputs, resolve_output
from victoraizen.raster import render_png

# --------------------------------------------------------------- resolving
def resolve_input(arg):
    for cand in (Path(arg), INPUT_DIR / arg):
        if cand.is_file():
            return cand
    sys.exit(f"Input not found: {arg}  (also looked in {INPUT_DIR})")


# -------------------------------------------------------------------- main
def build_parser():
    d = Params()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", help="image path, or a file name inside inputs/ (omit to choose from a list)")
    ap.add_argument("output", nargs="?", help="output path (omit to use outputs/<input name>)")
    ap.add_argument("--format", choices=[f for f, _ in FORMATS], help="output type (omit to be asked)")
    ap.add_argument("--png-width", type=int, default=None, help="PNG width in px (height follows aspect ratio)")
    ap.add_argument("--png-height", type=int, default=None, help="PNG height in px (width follows aspect ratio)")
    ap.add_argument("--colors", type=int, default=d.colors, help="max colors incl. background")
    ap.add_argument("--scale", type=float, default=d.scale)
    ap.add_argument("--blur", type=float, default=d.blur)
    ap.add_argument("--halo", type=float, default=d.halo)
    ap.add_argument("--min-area", type=int, default=d.min_area)
    ap.add_argument("--label-smooth", type=float, default=d.label_smooth)
    ap.add_argument("--close-gaps", type=int, default=d.close_gaps)
    ap.add_argument("--merge-de", type=float, default=d.merge_de)
    ap.add_argument("--merge-area", type=int, default=d.merge_area)
    ap.add_argument("--smooth", type=float, default=d.smooth, help="border smoothing sigma")
    ap.add_argument("--snap-tol", type=float, default=d.snap_tol)
    ap.add_argument("--corner-thr", type=float, default=d.corner_thr)
    ap.add_argument("--corner-win", type=int, default=d.corner_win)
    ap.add_argument("--line-tol", type=float, default=d.line_tol)
    ap.add_argument("--curve-tol", type=float, default=d.curve_tol)
    ap.add_argument("--seam", type=float, default=d.seam, help="same-color stroke width hiding anti-alias seams; 0 = off")
    ap.add_argument("--removebg", action="store_true")
    ap.add_argument("--transparent", action="store_true")
    ap.add_argument("--debug", action="store_true")
    return ap


def process(inp, base, fmt, a, params):
    res = vectorize(load_image(str(inp)), params, debug_base=str(base) if a.debug else None)
    written = []
    if fmt in ("svg", "both"):
        path = f"{base}.svg"
        write_svg(path, res["layers"], res["bg_hex"], res["w"], res["h"], res["ow"], res["oh"],
                  res["transparent"])
        written.append(path)
    if fmt in ("png", "both"):
        w, h = res["w"], res["h"]
        if a.png_width:
            ow_, oh_ = a.png_width, max(1, round(a.png_width * h / w))
        elif a.png_height:
            oh_, ow_ = a.png_height, max(1, round(a.png_height * w / h))
        else:
            ow_, oh_ = w, h
        path = f"{base}.png"
        render_png(res["layers"], None if res["transparent"] else res["bg_bgr"], w, h, ow_, oh_, path)
        written.append(f"{path} ({ow_}x{oh_})")
    cols = sorted({l[1] for l in res["layers"]})
    return written, [res["bg_hex"]] + cols, len(res["layers"])


def main():
    a = build_parser().parse_args()
    INPUT_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    inputs = [resolve_input(a.input)] if a.input else choose_inputs()
    if a.output and len(inputs) > 1:
        sys.exit("An explicit output path only works with a single input file.")

    used, plan = set(), []
    for inp in inputs:
        base, ext_fmt = resolve_output(a.output, inp, used)
        plan.append((inp, base, ext_fmt))

    # output type: --format wins, then the extension of an explicit output, else ask
    fmt = a.format or (plan[0][2] if a.output else None) or choose_format()

    params = Params(**{k: v for k, v in vars(a).items() if k in Params.__dataclass_fields__})
    failed = 0
    for inp, base, _ in plan:
        print(f"\n{inp.name} ...")
        try:
            written, colors, n = process(inp, base, fmt, a, params)
        except (Exception, SystemExit) as e:  # keep going in batch mode
            failed += 1
            print(f"  FAILED: {e}")
            continue
        for w in written:
            print(f"  wrote {w}")
        print(f"  colors: {', '.join(colors)} | paths: {n}")
    print(f"\nDone: {len(plan) - failed} ok, {failed} failed. Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()