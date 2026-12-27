"""A page that a browser opens, to check, print and sign."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping, Sequence
from html import escape
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_LOOK = """
body { font: 15px/1.5 system-ui, sans-serif; color: #1c2430;
  max-width: 860px; margin: 32px auto; padding: 0 16px; }
h1 { font-size: 26px; margin-bottom: 4px; }
h2 { font-size: 18px; margin-top: 28px; }
table { border-collapse: collapse; width: 100%; }
th, td { border-bottom: 1px solid #d5dae1; padding: 5px 8px;
  text-align: left; vertical-align: top; }
img { width: 100%; }
.warn { border-left: 4px solid #c92a2a; padding: 8px 12px;
  background: #fdf1f1; }
.sign td { height: 56px; }
@media print { body { margin: 0; } h2 { break-after: avoid; }
  tr, img { break-inside: avoid; } }
"""


def write_page(path: Path, title: str, parts: Sequence[str]) -> Path:
    """Write the parts, already in HTML, in one file."""
    path.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>{escape(title)}</title><style>{_LOOK}</style></head>"
        f"<body>{''.join(parts)}</body></html>\n",
        encoding="utf-8",
    )
    return path


def make_table(columns: Mapping[str, Any]) -> str:
    """Return a table, with the title of each column."""
    table = pd.DataFrame(
        {name: list(values) for name, values in columns.items()}
    )
    head = "".join(f"<th>{escape(c)}</th>" for c in table)
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{escape(_write(v))}</td>" for v in row)
        + "</tr>"
        for row in table.itertuples(index=False)
    )
    return f"<table><tr>{head}</tr>{rows}</table>"


def make_list(lines: Iterable[str]) -> str:
    """Return a list with one point for each line."""
    return (
        "<ul>"
        + "".join(f"<li>{escape(line)}</li>" for line in lines)
        + "</ul>"
    )


def make_picture(figure: Figure, alt: str = "") -> str:
    """Return a figure inside of the page, and close it."""
    import matplotlib.pyplot as plt

    kept = BytesIO()
    figure.savefig(kept, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    data = base64.b64encode(kept.getvalue()).decode()
    return (
        f'<img alt="{escape(alt)}" src="data:image/png;base64,{data}">'
    )


def make_signatures(people: Mapping[str, str]) -> str:
    """Return the table to sign: the role and the name of each."""
    return (
        '<table class="sign"><tr><th></th><th>Name</th><th>Date</th>'
        "<th>Signature</th></tr>"
        + "".join(
            f"<tr><td>{who}</td><td>{escape(name)}</td><td></td>"
            "<td></td></tr>"
            for who, name in people.items()
        )
        + "</table>"
    )


def _write(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.0f}" if value >= 20 else f"{value:.3g}"
    return str(value)
