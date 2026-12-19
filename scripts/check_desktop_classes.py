#!/usr/bin/env python3
"""List the Tailwind classes desktop/plugin.js uses that the Hermes app's CSS lacks.

The Desktop app and the Webapp ship a precompiled stylesheet: a class no core
component uses (an arbitrary value such as ``max-w-[860px]``, a responsive
``md:`` variant, ``focus:border-(--ui-accent)``...) silently does nothing in a
plugin. Run this after touching the plugin's classes:

    python3 scripts/check_desktop_classes.py desktop/plugin.js \\
        ~/.hermes/hermes-agent/apps/desktop/dist-webapp/assets/main-*.css [more.css ...]

Only class contexts are read: ``className: '...'``, string literals inside
``cn(...)`` (except values compared with ``===``) and module-level
``const NAME = '...'`` constants that are used as a class. Exit status
is 1 when a class is missing from every stylesheet given.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BACKSLASH = chr(92)
LITERAL = re.compile(r"'([^'\n]*)'")
COMPARED = re.compile(r"[=!]==\s*$")
CLASSNAME = re.compile(r"className:\s*'([^'\n]*)'")
CONST = re.compile(r"^const ([A-Z_]+) =\s*'([^'\n]*)'", re.M)
TOKEN = re.compile(r"^!?[A-Za-z0-9@:\[\]()\-_./%#,]+$")


def cn_bodies(src: str):
    """Yield the argument text of every ``cn(...)`` call (parentheses balanced)."""
    for m in re.finditer(r"\bcn\(", src):
        depth, i = 1, m.end()
        while i < len(src) and depth:
            ch = src[i]
            if ch == "'":
                end = src.find("'", i + 1)
                i = end if end > 0 else len(src)
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        yield src[m.end(): i - 1]


def classes_in(src: str) -> set[str]:
    literals = CLASSNAME.findall(src)
    bodies = list(cn_bodies(src))
    for body in bodies:
        # A literal compared against (`kind === 'bad'`) is data, not a class.
        literals += [m.group(1) for m in LITERAL.finditer(body) if not COMPARED.search(body[: m.start()])]
    # A constant counts only where it is used as a class: `className: NAME` or inside cn(...).
    for name, value in CONST.findall(src):
        word = re.compile(rf"\b{name}\b")
        if re.search(rf"className:\s*{name}\b", src) or any(word.search(b) for b in bodies):
            literals.append(value)
    out: set[str] = set()
    for lit in literals:
        out.update(tok for tok in lit.split() if TOKEN.match(tok))
    return out


def escape(tok: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_") else BACKSLASH + c for c in tok)


def present(css: str, tok: str) -> bool:
    sel = "." + escape(tok)
    i = css.find(sel)
    while i >= 0:
        nxt = css[i + len(sel): i + len(sel) + 1]
        if not (nxt.isalnum() or nxt in "-_" or nxt == BACKSLASH):
            return True
        i = css.find(sel, i + 1)
    return False


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__.strip())
        return 2
    src = Path(argv[1]).read_text(encoding="utf-8")
    css = "\n".join(Path(p).read_text(encoding="utf-8") for p in argv[2:])
    found = sorted(classes_in(src))
    missing = [tok for tok in found if not present(css, tok)]
    print(f"checked {len(found)} classes; missing {len(missing)}")
    for tok in missing:
        print(f"  {tok}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
