"""The page of a blast, to check and sign."""

from __future__ import annotations

import base64
from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from ._zones import BlastZones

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
_HOLES = {
    "burden": "Burden (m)",
    "stemming": "Stemming (m)",
    "diameter": "Diameter (mm)",
    "charge_per_metre": "Charge (kg/m)",
    "charge": "Charge at the same time (kg)",
    "careful": "Careful throw (m)",
    "middle": "Usual farthest rock (m)",
    "high": "Passed by 5 blasts in 100 (m)",
}
_DO = {
    "empty": "Nobody in it",
    "close": "Close and guard",
    "check": "Check",
}


#: What the notes say in Python, and on paper.
_WORDS = {
    ", then fit again with `throws`": "",
    "Compare it with plot(background='satellite'), then go and see "
    "the places of to_visit.": "Compare it with a satellite image, "
    "then go and see the nearest places.",
    ", and add them with `visited`": "",
    ", then fit again": "",
    "Give this `frequency` to max_charge.": "Count it in the charge.",
    "Write the one of your national regulation in "
    "`people_distance`.": "The national regulation can ask for more.",
    "Without `charge`": "Without the charge",
    "is not in `holes`": "is not in the plan",
}


def write_report(
    zones: BlastZones,
    path: Path,
    title: str,
    author: str,
    reviewer: str,
    background: str | None,
) -> Path:
    rules, places = zones.rules_, zones.places_
    inside = places[places["to_do"] != ""]
    checked = (
        f"Checked by {escape(reviewer)}."
        if reviewer
        else "<b>No blaster has checked this study.</b>"
    )
    limits = {
        "Speed at a house": f"{rules.speed:g} mm/s",
        "Air": "" if rules.air is None else f"{rules.air:g} dB",
        "No blast closer to a house": f"{rules.house_distance:g} m",
        "Other places": f"{rules.other_distance:g} m",
        "People": (
            "Not given: write the one of the national regulation"
            if rules.people_distance is None
            else f"{rules.people_distance:g} m"
        ),
    }
    parts = [
        f"<h1>{escape(title)}</h1>",
        f"<p>{date.today():%Y-%m-%d}"
        f"{f' · {escape(author)}' if author else ''}</p>",
        f'<p class="warn">{checked} This study advises. The person '
        "who signs the blast decides, and can only make a zone "
        "larger.</p>",
        "<h2>Zones around the blast</h2>",
        _table(
            {
                "Zone": zones.zones_["zone"].str.capitalize(),
                "Distance (m)": zones.zones_["distance"],
                "Meaning": zones.zones_["meaning"],
                "Reason": zones.zones_["reason"],
            }
        ),
        _picture(zones, "map", background),
        "<h2>Before the blast</h2>",
        _table(
            {
                "Place": inside["place"],
                "Kind": inside["kind"].str.capitalize(),
                "Name": inside["name"],
                "Distance (m)": inside["distance"],
                "To do": inside["to_do"].map(_DO),
                "Seen on the field": inside["visited"].map(
                    {True: "Yes", False: "No"}
                ),
            }
        )
        if len(inside)
        else "<p>No known place is in the zone of the people. Look on "
        "the field.</p>",
        "<h2>Plan of the holes</h2>",
        _table(
            {
                name: zones.throw_[column]
                for column, name in _HOLES.items()
                if column in zones.throw_
            }
        ),
        _picture(zones, "throw", None),
        f"<h2>Rules: {escape(rules.name)}</h2>",
        _table(
            {"Limit": list(limits), "Value": list(limits.values())}
        ),
        _list(rules.sources),
        "<h2>To know</h2>",
        _list(map(_say, zones.fit_log_)),
        "<h2>To know about all the quarry</h2>",
        _list(map(_say, zones.near_.fit_log_)),
        "<h2>Signatures</h2>",
        '<table class="sign"><tr><th></th><th>Name</th><th>Date</th>'
        "<th>Signature</th></tr>"
        + "".join(
            f"<tr><td>{who}</td><td>{escape(name)}</td><td></td>"
            "<td></td></tr>"
            for who, name in (
                ("Study", author),
                ("Blaster", reviewer),
                ("Company", ""),
            )
        )
        + "</table>",
    ]
    path.write_text(
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>{escape(title)}</title><style>{_LOOK}</style></head>"
        f"<body>{''.join(parts)}</body></html>\n",
        encoding="utf-8",
    )
    return path


def _say(line: str) -> str:
    for python, words in _WORDS.items():
        line = line.replace(python, words)
    return line


def _table(columns: dict[str, Any]) -> str:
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


def _write(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.0f}" if value >= 20 else f"{value:.3g}"
    return str(value)


def _list(lines: Any) -> str:
    return (
        "<ul>"
        + "".join(f"<li>{escape(line)}</li>" for line in lines)
        + "</ul>"
    )


def _picture(
    zones: BlastZones, kind: str, background: str | None
) -> str:
    import matplotlib.pyplot as plt

    figure = zones.plot(kind, background=background).figure
    kept = BytesIO()
    figure.savefig(kept, format="png", dpi=130, bbox_inches="tight")
    plt.close(figure)
    data = base64.b64encode(kept.getvalue()).decode()
    return f'<img alt="" src="data:image/png;base64,{data}">'
