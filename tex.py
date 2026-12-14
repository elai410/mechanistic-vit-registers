"""A table as LaTeX, for \\input in a paper.

write_tex(path, rows) writes the rows as a tabular with booktabs rules: one line per row, the
columns in the order of the rows' keys, numbers set to three places, no caption and no label.
The paper wraps it and gives it a caption:

    \\begin{table} \\caption{...} \\centering \\small \\input{table_registers} \\end{table}

It needs \\usepackage{booktabs}. A table that is wider than the text block can be set smaller
or cut down to the columns the paper uses.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$", "{": r"\{", "}": r"\}",
            "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _missing(value) -> bool:
    return value is None or value == "" or (isinstance(value, float) and math.isnan(value))


def cell(value) -> str:
    """One cell: three places for a float, LaTeX's special characters escaped, a minus sign where a number is negative."""
    if _missing(value):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        value = f"{value:.3f}"
    text = "".join(_SPECIAL.get(ch, ch) for ch in str(value))
    return re.sub(r"(?<![\w.,])-(?=[\d.])", r"$-$", text)


def write_tex(path: str, rows, columns: Optional[Sequence[str]] = None, note: str = "") -> None:
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    rows = list(rows)
    if not rows:
        return
    cols: List[str] = list(columns or [])
    if not cols:
        for r in rows:
            cols += [k for k in r if k not in cols]

    def numeric(c: str) -> bool:
        values = [r.get(c) for r in rows if not _missing(r.get(c))]
        return bool(values) and all(not isinstance(v, bool) and (isinstance(v, (int, float)) or bool(_NUMBER.match(str(v)))) for v in values)

    lines = [f"% {note}"] if note else []
    lines += ["% Written by the project's scripts from the saved results. Needs \\usepackage{booktabs}.",
              "\\begin{tabular}{" + "".join("r" if numeric(c) else "l" for c in cols) + "}", "\\toprule",
              " & ".join(cell(c) for c in cols) + " \\\\", "\\midrule"]
    lines += [" & ".join(cell(r.get(c)) for c in cols) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
