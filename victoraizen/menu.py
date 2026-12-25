"""Interactive prompts and input/output folders shared by main.py and victoraizen.py."""
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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
    width = max(len(f.name) for f in files)
    for i, f in enumerate(files, 1):
        st = f.stat()
        when = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"  {i:>2}) {f.name:<{width}} {when}  {human_size(st.st_size):>9}")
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


def _show(value):
    if value is None:
        return "auto"
    return {True: "on", False: "off"}[value] if isinstance(value, bool) else str(value)


def choose_settings(parser, args, skip=()):
    """Ask for default or custom settings; edits args in place, starting from the parser's defaults."""
    print("\nSettings:\n\n  1) Default\n  2) Custom")
    while (s := ask("\nChoose [1]: ") or "1") not in ("1", "2"):
        print("  Invalid choice, try again.")
    if s == "1":
        return
    options = [o for o in parser._actions
               if o.option_strings and o.dest != "help" and o.dest not in skip]
    while True:
        print()
        for i, o in enumerate(options, 1):
            value = getattr(args, o.dest)
            mark = "*" if value != o.default else " "
            print(f" {mark}{i:>2}) {o.dest.replace('_', '-'):<13} {_show(value):<8} {o.help or ''}")
        s = ask("\nNumber to change, Enter to start: ")
        if not s:
            return
        if not (s.isdigit() and 1 <= int(s) <= len(options)):
            print("  Invalid choice, try again.")
            continue
        o = options[int(s) - 1]
        if o.nargs == 0:  # on/off flag
            setattr(args, o.dest, not getattr(args, o.dest))
            continue
        choices = f" ({'/'.join(o.choices)})" if o.choices else ""
        text = ask(f"{o.dest.replace('_', '-')}{choices} [Enter = default {_show(o.default)}]: ")
        try:
            value = (o.type or str)(text) if text else o.default
        except ValueError:
            print(f"  Not a valid number: {text}")
            continue
        if text and o.choices and value not in o.choices:
            print(f"  Must be one of: {', '.join(o.choices)}")
            continue
        setattr(args, o.dest, value)


# --------------------------------------------------------------- resolving
def resolve_output(out_arg, inp, used):
    """-> (base path without extension, format from extension or None)."""
    fmt, named = None, False
    if out_arg:
        p = Path(out_arg)
        if out_arg.endswith(("/", "\\")) or p.is_dir():
            base = p / inp.stem
        elif p.suffix.lower() in (".svg", ".png"):
            base, fmt, named = p.with_suffix(""), p.suffix.lower()[1:], True
        else:
            base, named = p, True
    else:
        base = OUTPUT_DIR / inp.stem
    if str(base) in used:  # logo.png + logo.jpg in one batch must not overwrite each other
        base = base.with_name(f"{base.name}_{inp.suffix.lower().lstrip('.')}")
    if not named:  # automatic names never overwrite an earlier result
        first, n = base, 2
        while str(base) in used or any(Path(f"{base}.{e}").exists() for e in ("svg", "png")):
            base, n = first.with_name(f"{first.name}_{n}"), n + 1
    used.add(str(base))
    base.parent.mkdir(parents=True, exist_ok=True)
    return base, fmt
