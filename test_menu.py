"""Run: python test_menu.py"""
import tempfile
from pathlib import Path
from unittest.mock import patch

from main import build_parser
from victoraizen.menu import choose_settings, parse_selection, resolve_output


def settings(*answers):
    ap = build_parser()
    args = ap.parse_args(["", ""])
    with patch("builtins.input", side_effect=answers), patch("builtins.print"):
        choose_settings(ap, args)
    return {k: v for k, v in vars(args).items() if v != ap.get_default(k) and k not in ("input", "output")}


assert settings("") == {}                                      # default
assert settings("2", "") == {}                                 # custom, nothing changed
assert settings("2", "1", "5", "") == {"colors": 5}
assert settings("2", "1", "5", "1", "", "") == {}              # Enter restores the default
assert settings("9", "2", "99", "1", "abc", "") == {}          # invalid answers change nothing
flags = [o.dest for o in build_parser()._actions if o.option_strings and o.dest != "help"]
assert settings("2", str(flags.index("repair") + 1), "") == {"repair": False}
assert settings("2", str(flags.index("tracer") + 1), "nope", "") == {}
assert parse_selection("1,3-4", 4) == [0, 2, 3] and parse_selection("5", 4) is None

with tempfile.TemporaryDirectory() as tmp, patch("victoraizen.menu.OUTPUT_DIR", Path(tmp)):
    def name(inp="logo.png", used=None, out=None):
        return resolve_output(out, Path(inp), set() if used is None else used)[0].name

    assert name() == "logo"
    Path(tmp, "logo.svg").touch()
    assert name() == "logo_2"                                  # never overwrite an earlier result
    assert name(out=tmp) == "logo_2"                           # same when only a folder is given
    assert name(out=str(Path(tmp, "logo.svg"))) == "logo"      # an explicit file name is kept
    Path(tmp, "logo_2.png").touch()
    assert name() == "logo_3"
    used = set()
    assert [name("logo.png", used), name("logo.jpg", used), name("logo_3.png", used)] == ["logo_3", "logo_4", "logo_3_png"]
print("ok")
