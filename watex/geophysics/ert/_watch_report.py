"""The report of a line that is measured often."""

from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

from ...utils._page import (
    make_list,
    make_picture,
    make_signatures,
    make_table,
    write_page,
)

if TYPE_CHECKING:
    from ._watch import ZoneWatch

_WORDS = {
    "alarm": "ALARM",
    "watch": "To watch",
    "normal": "Normal",
}
_DO = {
    "alarm": "Visit the place now, and follow the emergency plan of "
    "the site. Measure the line again.",
    "watch": "Measure the line again as soon as possible.",
    "normal": "Continue the usual measurements.",
}


def write_report(
    watch: ZoneWatch,
    path: Path,
    title: str,
    author: str,
    reviewer: str,
) -> Path:
    """Write the page, with the state of each zone first."""
    lapse, zones = watch.lapse_, watch.zones_
    last = lapse.dates_[-1]
    checked = (
        f"Checked by {escape(reviewer)}."
        if reviewer
        else "<b>No engineer has checked this report.</b>"
    )
    quality = lapse.quality_.tail(12)
    alarms = watch.alarms_
    shown = zones.loc[zones["state"] != "normal", "zone"].tolist()
    if not shown:
        # The nearest one to its limit.
        part = zones["difference"].abs() / zones["fall"]
        shown = [zones["zone"].iloc[int(part.argmax())]]
    parts = [
        f"<h1>{escape(title)}</h1>",
        f"<p>Measured on {escape(last)} · written on "
        f"{date.today():%Y-%m-%d}"
        f"{f' · {escape(author)}' if author else ''}</p>",
        f'<p class="warn">{checked} An alarm does not prove a leak, '
        "and no alarm does not prove that there is none. This report "
        "helps the inspection of the site and does not replace it."
        "</p>",
        f"<h2>State of the zones, {escape(last)}</h2>",
        make_table(
            {
                "Zone": zones["zone"],
                "Place (m)": [
                    f"{z.x1:g} to {z.x2:g}, {z.depth1:g} to "
                    f"{z.depth2:g} deep"
                    for z in zones.itertuples()
                ],
                "State": zones["state"].map(_WORDS),
                "Difference": zones["difference"].map(
                    "{:+.0f}%".format
                ),
                "Usual range": [
                    f"{-z.fall:.0f}% to {z.rise:+.0f}%"
                    for z in zones.itertuples()
                ],
                "Measured": zones["seen"].map("{:.0%}".format),
                "Since": zones["since"].replace("", "-"),
                "To do": zones["state"].map(_DO),
            }
        ),
        "<h2>Change of the ground</h2>",
        make_picture(
            lapse.plot(last, kind="clear").figure,
            f"Section of the change, {last}",
        ),
        "<p>Only the changes that are larger than the errors.</p>",
        "<h2>History of the zones</h2>",
        *(
            make_picture(watch.plot(name).figure, f"History of {name}")
            for name in shown
        ),
        "<p>Only the zones to look at. The table above has all of "
        "them.</p>",
        "<h2>Alarms until now</h2>",
        make_table(
            {
                "Zone": alarms["zone"],
                "From": alarms["from"],
                "To": alarms["to"],
                "Largest difference": alarms["largest"].map(
                    "{:+.0f}%".format
                ),
            }
        )
        if len(alarms)
        else "<p>None.</p>",
        "<h2>Quality of the last measurements</h2>",
        make_table(
            {
                "Date": quality.index,
                "Measurements": quality["n_data"],
                "That do not fit": quality["n_doubtful"],
                "Misfit (%)": quality["misfit"],
            }
        ),
        "<h2>To know</h2>",
        make_list(
            [
                f"The first {watch.n_normal} dates, from "
                f"{lapse.dates_[0]} to "
                f"{lapse.dates_[watch.n_normal - 1]}, are taken as "
                "normal.",
                f"An alarm needs {watch.repeat} date(s) in a row "
                "outside of the usual range.",
                "A change smaller than the usual range is not seen. "
                "The true change is often larger than the one shown.",
                *(
                    line.replace(
                        "`n_normal`", "the number of normal dates"
                    )
                    for line in watch.fit_log_
                ),
            ]
        ),
        "<h2>Signatures</h2>",
        make_signatures(
            {"Study": author, "Engineer": reviewer, "Site": ""}
        ),
    ]
    return write_page(path, title, parts)
