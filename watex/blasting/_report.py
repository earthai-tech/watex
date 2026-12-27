"""The page of a blast, to check and sign."""

from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from ..utils._page import (
    make_list,
    make_picture,
    make_signatures,
    make_table,
    write_page,
)

if TYPE_CHECKING:
    from ._zones import BlastZones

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
        make_table(
            {
                "Zone": zones.zones_["zone"].str.capitalize(),
                "Distance (m)": zones.zones_["distance"],
                "Meaning": zones.zones_["meaning"],
                "Reason": zones.zones_["reason"],
            }
        ),
        _picture(zones, "map", background),
        "<h2>Before the blast</h2>",
        make_table(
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
        make_table(
            {
                name: zones.throw_[column]
                for column, name in _HOLES.items()
                if column in zones.throw_
            }
        ),
        _picture(zones, "throw", None),
        f"<h2>Rules: {escape(rules.name)}</h2>",
        make_table(
            {"Limit": list(limits), "Value": list(limits.values())}
        ),
        make_list(rules.sources),
        "<h2>To know</h2>",
        make_list(map(_say, zones.fit_log_)),
        "<h2>To know about all the quarry</h2>",
        make_list(map(_say, zones.near_.fit_log_)),
        "<h2>Signatures</h2>",
        make_signatures(
            {"Study": author, "Blaster": reviewer, "Company": ""}
        ),
    ]
    return write_page(path, title, parts)


def _say(line: str) -> str:
    for python, words in _WORDS.items():
        line = line.replace(python, words)
    return line


def _picture(
    zones: BlastZones, kind: str, background: str | None
) -> str:
    return make_picture(zones.plot(kind, background=background).figure)
