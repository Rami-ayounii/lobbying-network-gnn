"""Convert a percent-format Python script (# %% / # %% [markdown]) into a .ipynb file.

Usage: python tools/py2nb.py SRC.py OUT.ipynb
Stdlib only, so it runs in any interpreter.
"""
import json
import re
import sys

CELL_RE = re.compile(r"^# %%(.*)$")


def _strip(lines):
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def convert(src_text):
    cells, kind, buf = [], None, []

    def flush():
        lines = _strip(list(buf))
        if kind is None or not lines:
            return
        if kind == "markdown":
            lines = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in lines]
            cells.append({"cell_type": "markdown", "metadata": {},
                          "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]})

    for line in src_text.splitlines():
        m = CELL_RE.match(line)
        if m:
            flush()
            kind = "markdown" if "[markdown]" in m.group(1) else "code"
            buf = []
        else:
            buf.append(line)
    flush()
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:03d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8") as f:
        nb = convert(f.read())
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(nb['cells'])} cells")
