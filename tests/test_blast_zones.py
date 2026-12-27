"""Zones around a blast, and the report."""

import re

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.blasting._throw import careful_throw
from watex.exceptions import SurveyError, ValidationError

QUARRY = [(0, 0), (200, 0), (200, 150), (0, 150)]
HOLES = {"diameter": 89, "burden": 3, "stemming": 2.5, "charge": 60}


def around(rules="france", **more):
    places = pd.DataFrame(
        {
            "kind": ["building", "building", "road", "sacred place"],
            "name": ["School & co", "", "", "Tree"],
            "easting": [650, 200, 320, 100],
            "northing": [100, 1500, 50, 300],
        }
    )
    return wx.BlastSurroundings(rules=rules, **more).fit(
        QUARRY, places
    )


@pytest.fixture
def zones():
    return wx.BlastZones().fit(around(), HOLES)


def test_the_formula_equals_the_report_of_its_author():
    """Terrock 2022, table 7: holes at 80 degrees, 7.5 kg/m."""
    stemming = [3.0, 3.2, 3.4, 3.6, 3.8, 4.0]
    design = pd.DataFrame({"burden": 9.0, "stemming": stemming})
    found = careful_throw(design.assign(charge_per_metre=7.5))
    # The paper gives the throw of a rock that leaves at 70 degrees.
    found = found * np.sin(np.radians(140))
    np.testing.assert_allclose(
        found, [38, 32, 27, 24, 20, 18], atol=0.6
    )


def test_a_zone_is_never_under_the_rules(zones):
    assert zones.people_ == 500
    reason = zones.zones_.set_index("zone")["reason"]
    assert reason["people"] == "usual distance, not your law"
    assert any("national regulation" in t for t in zones.fit_log_)
    rules = wx.blast_rules("france").change(people_distance=650)
    mine = wx.BlastZones().fit(around(rules), HOLES)
    assert mine.people_ == 650
    assert mine.zones_["reason"][0] == "the rules"
    assert not any("national" in line for line in mine.fit_log_)
    assert list(reason.index) == [
        *("people", "machines", "vibration", "air")
    ]
    assert zones.machines_ < zones.people_
    # Even with many short throws, the factor of the author stays.
    rules = wx.BlastRules(people_distance=0)
    throws = pd.DataFrame({**HOLES, "distance": [5.0] * 40})
    near = around(rules)
    short = wx.BlastZones().fit(near, HOLES, throws=throws)
    careful = short.throw_["careful"][0]
    assert short.people_ == np.ceil(4 * careful / 10) * 10
    assert short.machines_ == np.ceil(2 * careful / 10) * 10
    assert any("only 0 m" in line for line in short.fit_log_)
    # And long ones make it larger.
    long = throws.assign(distance=400.0)
    long = wx.BlastZones().fit(near, HOLES, throws=long)
    assert long.people_ > short.people_ > careful


def test_the_worst_hole_counts():
    near = around(wx.BlastRules(people_distance=0))
    good = wx.BlastZones().fit(near, HOLES)
    bad = pd.DataFrame([HOLES, {**HOLES, "stemming": 1.0}])
    bad = wx.BlastZones().fit(near, bad)
    assert bad.people_ > 5 * good.people_
    log = " ".join(bad.fit_log_)
    assert "20 diameters" in log and "0.7 of the burden" in log


def test_the_vibration_is_the_one_of_the_law():
    near = around()
    found = wx.BlastZones().fit(near, HOLES)
    far = found.zones_.set_index("zone")["distance"]
    charge = near.law_.max_charge([far["vibration"]])["charge"][0]
    assert 60 <= charge < 60 * 1.1
    # A rule for the houses does not change the law itself.
    near = around(near.rules_.change(house_distance=500))
    other = wx.BlastZones().fit(near, HOLES)
    assert other.zones_["distance"][2] == far["vibration"]


def test_places_to_empty(zones):
    table = zones.places_.set_index("place")
    assert table["to_do"].to_dict() == {
        **{1: "empty", 3: "close", 4: "check", 2: ""}
    }
    assert table["distance"][1] == 450
    assert (np.diff(zones.places_["chance"]) <= 0).all()
    log = " ".join(zones.fit_log_)
    assert "1 buildings are in the zone" in log
    assert "Buildings where the air can pass the limit: 1" in log
    # Only a part of the quarry is blasted.
    part = [(0, 0), (20, 0), (20, 20), (0, 20)]
    found = wx.BlastZones().fit(around(), HOLES, blast=part)
    found = found.places_.set_index("place")
    assert found["distance"][1] == pytest.approx(np.hypot(630, 80))
    assert found["to_do"][1] == ""


def test_closer_than_the_rules():
    near = around("cote d'ivoire")
    found = wx.BlastZones().fit(near, HOLES)
    assert any("500 m of the rules: 1" in t for t in found.fit_log_)


def test_a_plan_without_the_charge():
    holes = {"charge_per_metre": 7.5, "burden": 3, "stemming": 3}
    found = wx.BlastZones().fit(around(), holes)
    assert found.zones_["zone"].tolist() == ["people", "machines"]
    assert any("Without `charge`" in line for line in found.fit_log_)
    rules = wx.BlastRules()
    found = wx.BlastZones().fit(around(rules), HOLES)
    assert "air" not in found.zones_["zone"].tolist()


@pytest.mark.parametrize(
    ("holes", "error", "match"),
    [
        ({**HOLES, "diameter": 3.5}, ValidationError, "in mm"),
        ({**HOLES, "burden": 0}, ValidationError, "over 0"),
        ({**HOLES, "burden": np.nan}, ValidationError, "over 0"),
        ({"burden": 3, "stemming": 3}, SurveyError, "diameter"),
        (pd.DataFrame(HOLES, index=[]), SurveyError, "empty"),
        ([3, 2], ValidationError, "table or a dict"),
    ],
)
def test_the_plan_is_checked(holes, error, match):
    with pytest.raises(error, match=match):
        wx.BlastZones().fit(around(), holes)


def test_the_input_is_checked(zones):
    with pytest.raises(ValidationError, match="BlastSurroundings"):
        wx.BlastZones().fit(QUARRY, HOLES)
    model = wx.BlastZones(people_factor=1)
    with pytest.raises(ValidationError, match="machine_factor"):
        model.fit(around(), HOLES)
    with pytest.raises(ValidationError, match="map"):
        zones.plot("report")
    with pytest.raises(ValidationError, match="people_distance"):
        wx.BlastRules(people_distance=-1)


def test_figures():
    part = [(0, 0), (20, 0), (20, 20), (0, 20)]
    found = wx.BlastZones().fit(around(), HOLES, blast=part)
    names = [
        t.get_text() for t in found.plot().get_legend().get_texts()
    ]
    assert "People, 500 m" in names and "This blast" in names
    # A color says what to do, not what the national distance allows.
    assert "Nobody in it" in names and "Far enough" not in names
    ax = found.plot("throw")
    assert "farther" in ax.get_ylabel()


def test_report(zones, tmp_path):
    path = zones.write_report(
        tmp_path / "blast.html", title="Blast <3>", author="Awa"
    )
    page = path.read_text(encoding="utf-8")
    assert "Blast &lt;3&gt;" in page and "<3>" not in page
    assert "No blaster has checked this study" in page
    assert "Not given: write the one of the national" in page
    assert "School &amp; co" in page and "Tree" in page
    assert page.count("data:image/png") == 2
    words = re.sub("<[^>]*>", " ", page)
    for python in ("`", "plot(", "to_visit", "fit again"):
        assert python not in words
    path = zones.write_report(path, reviewer="Koffi")
    page = path.read_text(encoding="utf-8")
    assert "Checked by Koffi" in page and "No blaster" not in page
    # A blast far from everything.
    alone = pd.DataFrame(columns=["kind", "easting", "northing"])
    near = wx.BlastSurroundings().fit(QUARRY, alone)
    far = wx.BlastZones().fit(near, HOLES).write_report(path)
    assert "Look on the field" in far.read_text(encoding="utf-8")


def test_the_map_colors_what_to_do(zones):
    """A house past the national distance can be in the zone."""
    near = around(wx.BlastRules(house_distance=100, speed=10))
    assert set(near.places_["status"]) == {"far enough"}
    ax = wx.BlastZones().fit(near, HOLES).plot()
    colors = {
        tuple(line.get_xydata()[0]): line.get_color()
        for line in ax.lines
        if len(line.get_xydata()) == 1
    }
    assert colors[650, 100] == "#c92a2a"
    assert colors[320, 50] == "#f08c00"
    assert colors[100, 300] == "#7048e8"
    assert colors[200, 1500] == "#2b8a3e"


@pytest.mark.parametrize("shift", [200, 700_000])
def test_a_blast_outside_of_the_quarry_is_refused(shift):
    """In another system, every house would look far away."""
    part = np.array([(20, 20), (60, 20), (60, 50)])
    with pytest.raises(SurveyError, match="same coordinate system"):
        wx.BlastZones().fit(around(), HOLES, blast=part + shift)
    one_wrong = part + [[0, 0], [0, 0], [shift, 0]]
    with pytest.raises(SurveyError, match="outside of the"):
        wx.BlastZones().fit(around(), HOLES, blast=one_wrong)
    found = wx.BlastZones().fit(around(), HOLES, blast=part - [40, 0])
    assert any("20 m outside" in note for note in found.fit_log_)
    found = wx.BlastZones().fit(around(), HOLES, blast=part)
    assert not any("outside of" in note for note in found.fit_log_)
