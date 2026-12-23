"""Write ``watex1.json``, the results of WATex 0.3.3 on field data.

The 2.0 options named ``"watex1"`` must give these numbers. The file
was made once and does not change. To make it again, use Python 3.10
with ``watex==0.3.3``, ``scikit-learn==1.2.1`` and ``requests``, then
run::

    python make_watex1.py
"""

import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from watex.datasets import (
    load_boundiali,
    load_gbalo,
    load_semien,
    load_tankesse,
)
from watex.methods import ResistivityProfiling, VerticalSounding

SEARCH_DEPTHS = (10, 20, 30, 45)


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item() if isinstance(value, np.generic) else value


def correct(frame):
    """Lines 2 and 3 of Gbalo are ten times too high in 0.3.3."""
    late = frame["station"] >= 100
    frame.loc[late, "resistivity"] //= 10
    return frame


def profile(frame, station=None):
    model = ResistivityProfiling(station=station, auto=station is None)
    model.fit(frame)
    names = (
        "sves",
        "power",
        "magnitude",
        "shape",
        "type",
        "sfi",
        "conductive_zone",
    )
    return {n: plain(getattr(model, f"{n}_")) for n in names}


def sounding(loader, index, depth, **options):
    model = VerticalSounding(search=depth)
    model.fit(loader(index_rhoa=index, **options))
    return plain(model.ohmic_area_)


result = {
    "watex": "0.3.3",
    "erp": {
        "gbalo": profile(correct(load_gbalo())),
        "tankesse": profile(load_tankesse()),
    },
    "ohmic_area": {
        name: {
            f"SE{i + 1}": {
                str(d): sounding(loader, i, d, **options)
                for d in SEARCH_DEPTHS
            }
            for i in range(count)
        }
        for name, loader, count, options in (
            ("gbalo", load_gbalo, 4, {"kind": "ves"}),
            ("boundiali", load_boundiali, 4, {}),
            ("semien", load_semien, 3, {}),
        )
    },
}
path = Path(__file__).with_name("watex1.json")
path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
