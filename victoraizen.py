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
import os
import sys
from datetime import datetime
from pathlib import Path

from victoraizen import Params, vectorize
from victoraizen.assemble import write_svg
from victoraizen.io_utils import load_image
from victoraizen.raster import render_png

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
FORMATS = [("svg", "SVG (vector)"), ("png", "PNG (raster, rendered from the vector)"),
           ("both", "SVG + PNG")]


# ------------------------------------------------------------ interaction
def ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        sys.exit("\nCancelled.")


def human_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def list_inputs():
    INPUT_DIR.mkdir(exist_ok=True)
    files = [f for f in INPUT_DIR.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS]
    return sorted(files, key=lambda f: f.stat().st_mtime, reverse=True)  # newest first


def parse_selection(text, n):
    """'2' / '1,3' / '1-3' / 'a' -> sorted list of 0-based indexes, or None if invalid."""
    text = text.lower().replace(" ", "")
    if text in ("a", "all"):
        return list(range(n))
    picked = set()
    for part in filter(None, text.split(",")):
        lo, _, hi = part.partition("-")
        if not lo.isdigit() or (_ and not hi.isdigit()):
            return None
        a, b = int(lo), int(hi or lo)
        if not (1 <= a <= b <= n):
            return None
        picked.update(range(a - 1, b))
    return sorted(picked) or None


def choose_inputs():
    files = list_inputs()
    if not files:
        sys.exit(f"No images found in {INPUT_DIR}\nPut a file there (png, jpg, webp, ...) or pass a path.")
    print(f"\nImages in {INPUT_DIR.name}/ (newest first):\n")
    for i, f in enumerate(files, 1):
        st = f.stat()
        when = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  {i:>2}) {f.name:<40} {when}  {human_size(st.st_size):>9}")
    while True:
        sel = parse_selection(ask("\nChoose file(s) [1 = newest; e.g. 2 or 1,3 or 1-3 or a = all]: ") or "1",
                              len(files))
        if sel:
            return [files[i] for i in sel]
        print("  Invalid choice, try again.")


def choose_format():
    print("\nOutput type:\n")
    for i, (_, label) in enumerate(FORMATS, 1):
        print(f"  {i}) {label}")
    while True:
        s = ask("\nChoose [1]: ") or "1"
        if s.isdigit() and 1 <= int(s) <= len(FORMATS):
            return FORMATS[int(s) - 1][0]
        print("  Invalid choice, try again.")


# --------------------------------------------------------------- resolving
def resolve_input(arg):
    for cand in (Path(arg), INPUT_DIR / arg):
        if cand.is_file():
            return cand
    sys.exit(f"Input not found: {arg}  (also looked in {INPUT_DIR})")


def resolve_output(out_arg, inp, used):
    """-> (base path without extension, format from extension or None)."""
    fmt = None
    if out_arg:
        p = Path(out_arg)
        if out_arg.endswith(("/", "\\")) or p.is_dir():
            base = p / inp.stem
        elif p.suffix.lower() in (".svg", ".png"):
            base, fmt = p.with_suffix(""), p.suffix.lower()[1:]
        else:
            base = p
    else:
        base = OUTPUT_DIR / inp.stem
    if str(base) in used:  # logo.png + logo.jpg in one batch must not overwrite each other
        base = base.with_name(f"{base.name}_{inp.suffix.lower().lstrip('.')}")
    used.add(str(base))
    base.parent.mkdir(parents=True, exist_ok=True)
    return base, fmt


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