import json
from pathlib import Path

import pytest

import watex as wx
from watex import datasets
from watex.exceptions import ValidationError, WatexWarning
from watex.io import read_erp, read_soundings, read_ves

REFERENCE = json.loads(
    (Path(__file__).parent / "reference" / "watex1.json").read_text(
        encoding="utf8"
    )
)


@pytest.mark.parametrize(
    ("load", "names"),
    [
        (
            lambda **k: datasets.load_gbalo("ves", **k),
            ["SE1", "SE2", "SE3", "SE4"],
        ),
        (datasets.load_boundiali, ["SE1", "SE2", "SE3", "SE4"]),
        (datasets.load_semien, ["SE1", "SE2", "SE3"]),
    ],
    ids=["gbalo", "boundiali", "semien"],
)
def test_soundings_can_be_read(load, names):
    assert list(read_soundings(load(sounding=None))) == names
    for name in names:
        one = read_ves(load(sounding=name))
        assert one["ab2"].iloc[0] == 1
        assert len(one) >= 32
    with pytest.raises(ValidationError, match="sounding"):
        load(sounding="SE9")


@pytest.mark.parametrize(
    ("load", "lines", "clean"),
    [
        (datasets.load_gbalo, 3, [1, 2, 3]),
        (datasets.load_tankesse, 3, [1, 2]),
    ],
)
def test_profiles_can_be_read(load, lines, clean):
    everything = load()
    assert everything["line"].nunique() == lines
    assert sum(len(load(line=i + 1)) for i in range(lines)) == len(
        everything
    )
    for line in clean:
        read_erp(load(line=line))
    with pytest.warns(WatexWarning, match="jump"):
        read_erp(everything)
    with pytest.raises(ValidationError, match="line"):
        load(line=9)


def test_reference_zone_is_in_the_datasets():
    for name, load in (
        ("gbalo", wx.datasets.load_gbalo),
        ("tankesse", None),
    ):
        values = (load or datasets.load_tankesse)()[
            "resistivity"
        ].tolist()
        zone = REFERENCE["erp"][name]["conductive_zone"]
        assert any(
            values[i : i + len(zone)] == zone
            for i in range(len(values) - len(zone))
        )


def test_bagoue():
    frame = datasets.load_bagoue()
    assert frame.shape == (431, 12)
    assert len(frame[["easting", "northing"]].drop_duplicates()) == 294
    assert frame.isna().sum()[["ohmic_area", "lwi"]].tolist() == [
        7,
        14,
    ]
    x, y = datasets.load_bagoue(return_X_y=True)
    assert "flow" not in x
    assert y.min() >= 0


def test_unknown_kind():
    with pytest.raises(ValidationError, match="kind"):
        datasets.load_gbalo("edi")


def test_hongliu():
    frame = datasets.load_hongliu()
    assert frame.shape == (1148, 12)
    assert frame["borehole"].nunique() == 11
    assert frame["k"].notna().sum() == 382
    X, k = datasets.load_hongliu(return_X_y=True)
    assert k.name == "k"
    assert not {"k", "aquifer_group"} & set(X)
