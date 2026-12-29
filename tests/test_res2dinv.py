"""All the parts of a Res2dinv file, as its manual describes them."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, WatexWarning
from watex.io import read_ert_dates

END = ["0", "0", "0", "0"]


def write(path, line, end=(), *, kind=1, array=(), before=(), more=""):
    """Write a Wenner line, with other parts around its values."""
    frame = line.to_frame()
    rows = [
        f"{row.a:g} {row.m - row.a:g} {row.resistivity:.6f}{more}"
        for row in frame.itertuples()
    ]
    lines = ["Line", "2.0", str(kind), *array, str(len(rows)), "0"]
    path.write_text(
        "\n".join([*lines, *(before or ["0"]), *rows, *end])
    )
    return path


@pytest.fixture
def path(tmp_path):
    return tmp_path / "line.dat"


@pytest.fixture(scope="module")
def plan():
    return wx.make_survey(
        "wenner", n_electrodes=24, spacing=2, dipoles=range(1, 8)
    )


@pytest.fixture(scope="module")
def flat(plan):
    return plan.with_data(resistivity=np.full(len(plan), 100.0))


@pytest.fixture(scope="module")
def layers(plan):
    mesh = wx.Mesh2D.from_survey(plan)
    rho = mesh.fill(1000)
    rho[mesh.box(depth=(0, 4))] = 100
    ground = wx.Ground2D(mesh, rho)
    return ground.simulate(plan, noise=0.01, random_state=0)


REGIONS = [
    *["0", "2"],
    *["R", "10,2", "20,6", "300", "10"],
    *["T", "30,0", "30,3", "45,3", "50", "1"],
]


def test_known_regions(path, flat):
    line = wx.read_ert(write(path, flat, [*REGIONS, "0", "0"]))
    first, second = line.known["zones"]
    assert first["x"] == (10, 20)
    assert first["depth"] == (2, 6)
    # A large weight in Res2dinv is a small error here.
    assert first["error"] == pytest.approx(0.05)
    assert second["corners"] == [(30, 0), (30, 3), (45, 3)]
    assert second["error"] == pytest.approx(0.5)
    assert "2 known region(s)" in " ".join(line.log)


def test_the_inversion_uses_the_known_regions(path, layers):
    end = ["0", "1", "R", "10,6", "30,9", "4000", "20", *END]
    with_zone = wx.ERT().fit(write(path, layers, end))
    usual = wx.ERT().fit(write(path, layers, END))
    assert len(with_zone.settings_.zones) == 1

    def rock(ert):
        table = ert.section_
        inside = table["x"].between(12, 28)
        inside &= table["depth"].between(6.5, 8.5)
        return table[inside]["resistivity"].median()

    assert rock(usual) < 2000 < 3500 < rock(with_zone) < 4500
    # Those of the person come first, and nothing comes twice.
    mine = wx.KnownZone(500, x=(30, 40), depth=(1, 3))
    line = with_zone.survey_
    settings = wx.SectionSettings(zones=[mine]).with_known(line)
    assert settings.zones[0] == mine
    assert len(settings.with_known(line).zones) == 2
    # And the file can be left out.
    line = line.select(np.arange(len(line)))
    line.known = {}
    assert not wx.ERT().fit(line).settings_.zones


def test_a_region_smaller_than_a_block(path, layers):
    end = ["0", "1", "R", "10.1,2.01", "10.2,2.02", "50", "2", *END]
    ert = wx.ERT().fit(write(path, layers, end))
    assert "no block" in " ".join(ert.fit_log_)


def test_known_limits(path, layers):
    end = [
        *["0", "0", "0", "Sharp layers present"],
        *["Number of boundaries", "2"],
        *["Boundary 1 parameters", "Boundary type", "Layer"],
        *["Group weight", "1.0", "Number of points on boundary", "3"],
        *["x and z coordinates of pts", "0.0 4", "20 4", "46 4"],
        *["Boundary 2 parameters", "Boundary type", "Layer"],
        *["Group Weight", "1.0", "Number of points on boundary", "2"],
        *["x and z coordinates of points", "0.0 9", "46 9", "0", "0"],
    ]
    line = wx.read_ert(write(path, layers, end))
    assert line.known == {
        "borders": [[(0, 4), (20, 4), (46, 4)], [(0, 9), (46, 9)]]
    }
    # The limit at the right depth gives a better rock.
    rock = [
        ert.section_.query("5 < depth < 8 and 10 < x < 36")
        for ert in (wx.ERT().fit(layers), wx.ERT().fit(line))
    ]
    usual, better = (part["resistivity"].median() for part in rock)
    assert abs(np.log(better / 1000)) < abs(np.log(usual / 1000))


def test_floating_electrodes(path, plan):
    # A lake of 3 ohm.m, 2 to 4 m deep, on a clay and a sand.
    deep = np.interp(np.arange(47), [0, 23, 46], [2, 4, 2])
    mesh = wx.Mesh2D.from_survey(plan, rows=[2, 3, 4])
    place = mesh.centers
    bottom = np.interp(place["x"], np.arange(47), deep)
    rho = np.where(place["depth"] < bottom, 3.0, 60.0)
    line = wx.Ground2D(mesh, rho).simulate(
        plan, noise=0.01, random_state=0
    )
    end = [
        *["0", "0", "3", "Water resistivity", "3", "Water elevation"],
        *["10.0", "3", "0 8", "23 6", "46 8", "1", "0,0,0"],
    ]
    read = wx.read_ert(write(path, line, end))
    assert "floated" in " ".join(read.log)
    found = wx.ERT().fit(read)
    usual = wx.ERT().fit(write(path, line, END))
    errors = []
    for ert in (usual, found):
        table = ert.section_
        table = table[table["x"].between(12, 34)]
        under = np.interp(table["x"], np.arange(47), deep)
        water = table[table["depth"] < under - 0.3]["resistivity"]
        soil = table[table["depth"].between(under + 0.3, under + 3)]
        errors.append(np.abs(np.log(soil["resistivity"] / 60)).mean())
    np.testing.assert_allclose(water.median(), 3, rtol=0.1)
    # The ground under the lake is at least twice as good.
    assert errors[1] < errors[0] / 2


@pytest.mark.parametrize(
    "water",
    [
        ["50.00, -100.00, 200.00", "4.00", "1", "0"],
        ["50.00,-100.00,200.00,4,1", "0,0,0"],
    ],
)
def test_electrodes_under_water(path, flat, water):
    line = wx.read_ert(write(path, flat, ["0", "0", "1", *water]))
    assert (line.water.resistivity, line.water.level) == (50, 4)
    assert "under up to 4 m of water" in " ".join(line.log)
    np.testing.assert_allclose(line.data["resistivity"], 100)


def test_resistivities_that_count_the_water(path, plan):
    lake = plan.with_water(50, depth=4)
    mesh = wx.Mesh2D.from_survey(lake)
    ground = wx.Ground2D(mesh, 80)
    true = ground.simulate(lake, noise=0)
    # The program that wrote the file knew the water.
    other = plan.with_data(resistivity=ground.response(lake))
    end = ["0", "0", "1", "50,-100,200", "4", "0", "0"]
    line = wx.read_ert(write(path, other, end))
    np.testing.assert_allclose(
        line.data["resistance"], true.data["resistance"], rtol=1e-4
    )
    hill = ["2", "2", "0 0", "46 6", "1"]
    with pytest.raises(SurveyError, match="on dry ground"):
        wx.read_ert(write(path, other, [*hill, *end[1:]]))


def test_water_that_is_not_as_written(path, flat):
    hill = ["2", "2", "0 9", "46 9", "1", "0", "1"]
    line = wx.read_ert(write(path, flat, [*hill, "50,0,46", "4", "1"]))
    assert line.water is None
    assert "all the ground is higher" in " ".join(line.log)
    end = ["0", "0", "1", "50,10,46", "4", "1"]
    line = wx.read_ert(write(path, flat, end))
    assert "goes from 10 to 46 m only" in " ".join(line.log)


GPS = [
    "Global Coordinates present",
    "Number of coordinate points",
    "2",
    "Local Longitude Latitude",
]


def test_coordinates(path, flat):
    end = ["0", *GPS, "0 -5.03 7.69", "46 -5.02 7.70", *END]
    line = wx.read_ert(write(path, flat, end))
    assert list(line.coordinates) == ["x", "longitude", "latitude"]
    end = [*["2", "2", "0 90", "46 95", "1"], *GPS]
    end += ["0 80100 200300", "46 80140 200320", *END]
    line = wx.read_ert(write(path, flat, end))
    assert list(line.coordinates) == ["x", "easting", "northing"]
    assert line.electrodes["elevation"].iloc[-1] == 95
    # A selection keeps them.
    assert line.select([0, 1]).coordinates is line.coordinates


def test_the_topography_can_be_horizontal(path, flat):
    # A slope of 30 m for 40 m: 50 m of tape. The line has 46 m.
    hill = ["2", "0 100", "40 130", "1", *END]
    line = wx.read_ert(write(path, flat, ["1", *hill]))
    x = line.electrodes["x"]
    assert x.iloc[-1] == pytest.approx(46 * 0.8)
    assert line.electrodes["elevation"].iloc[-1] == pytest.approx(
        100 + 46 * 0.6
    )
    # The resistances were measured: on a slope they do not change.
    np.testing.assert_allclose(line.data["resistivity"], 100)
    assert "horizontal distances" in " ".join(line.log)
    # With 2, the points are on the tape too.
    both = wx.read_ert(write(path, flat, ["2", *hill]))
    height = both.topography["elevation"]
    assert height.iloc[-1] - height.iloc[0] == 30
    assert both.electrodes["x"].iloc[-1] < x.iloc[-1]


def test_known_regions_follow_the_slope(path, flat):
    end = ["1", "2", "0 100", "40 130", "1"]
    end += ["1", "R", "10,2", "20,6", "300", "10", "0", "0"]
    zone = wx.read_ert(write(path, flat, end)).known["zones"][0]
    assert zone["x"] == pytest.approx((8, 16))


def test_a_topography_at_another_place(path, flat):
    end = ["2", "2", "-20 90", "46 95", "1", *END]
    line = wx.read_ert(write(path, flat, end))
    assert "first electrode" in " ".join(line.log)


def test_an_unknown_end_does_not_stop_the_reading(path, flat):
    line = wx.read_ert(
        write(path, flat, ["0", "Made by an instrument"])
    )
    assert len(line) == len(flat)
    assert "not all understood" in " ".join(line.log)


DATES = [
    *["0", "Time sequence data", "Number of time sections", "3"],
    *["Time unit", "Hours", "Second time section interval", "1.0"],
    *["Third time section interval", "10"],
]


def test_several_dates(path, flat):
    write(path, flat, END, before=DATES, more=" 90 80")
    text = path.read_text().replace(" 90 80", " 0 80", 1)
    path.write_text(text)
    dates = read_ert_dates(path)
    assert list(dates) == ["0 Hours", "1 Hours", "10 Hours"]
    assert dates["10 Hours"].data["resistivity"].unique() == [80]
    # A measurement of 0 is missing.
    assert len(dates["1 Hours"]) == len(flat) - 1
    assert "missing" in " ".join(dates["1 Hours"].log)
    with pytest.raises(SurveyError, match="3 dates"):
        wx.read_ert(path)
    changes = wx.TimeLapse().fit(path)
    assert changes.dates_ == list(dates)
    assert changes.changes_["10 Hours"].median() == pytest.approx(
        -20, abs=2
    )


def test_errors_of_the_dates(path, flat):
    with pytest.raises(SurveyError, match="one date"):
        read_ert_dates(write(path, flat, END))
    with pytest.raises(SurveyError, match="Only a Res2dinv file"):
        read_ert_dates("line.csv")


def remote(distance, factor):
    return [
        "Remote electrodes included",
        "C2 remote electrode X, Y and Z location",
        f"23,{distance},0.0",
        "P2 remote electrode X, Y and Z location",
        f"{-distance},0,0",
        f"{factor} Geometric factor used",
    ]


def test_remote_electrodes(path):
    # What an instrument measures on 100 ohm.m, with B and N at 200 m.
    plan = wx.make_survey("pole_pole", n_electrodes=24, spacing=2)
    frame = plan.to_frame()
    a, m, far = frame["a"], frame["m"], 200.0
    parts = (
        1 / np.abs(a - m)
        - 1 / np.hypot(m - 23, far)
        - 1 / (a + far)
        + 1 / np.hypot(23 + far, far)
    )
    ideal = 100 * parts * np.abs(a - m)
    for name, values in {"Approximate": ideal, "Exact": 100}.items():
        line = plan.with_data(
            resistivity=np.broadcast_to(values, len(plan))
        )
        write(path, line, END, kind=2, array=remote(far, name))
        if ideal.min() < 80:
            with pytest.warns(WatexWarning, match="infinitely far"):
                read = wx.read_ert(path)
        else:
            read = wx.read_ert(path)
        # A uniform ground stays uniform.
        np.testing.assert_allclose(read.data["resistivity"], 100, 1e-5)
        assert "infinitely far" in " ".join(read.log)


def test_electrodes_in_a_borehole(path):
    rows = ["4 0 0 6 0 2 0 4 0 100", "4 0 0 6 0 2 0 4 -5 90"]
    head = ["T", "2", "11", "0", "Type", "0", "2", "1", "0"]
    path.write_text("\n".join([*head, *rows, *END]))
    with pytest.raises(SurveyError, match="borehole"):
        wx.read_ert(path)


def test_frequency_effect(path, flat):
    before = ["1", "Percent Frequency Effect", "Percent", "0.1 1"]
    write(path, flat, END, before=before, more=" 25")
    line = wx.read_ert(path)
    # (125 - 100) / 100 at the high frequency is 25 / 125 of the DC.
    np.testing.assert_allclose(line.data["chargeability"], 200)


def test_metal_factor(path, flat):
    # A frequency effect of 25 %, with 100 ohm.m at the low frequency,
    # is 80 ohm.m at the high one.
    values = {
        "Percent": (1e5 * (100 - 80) / 80**2, 200),
        # 1000 * M / resistivity, for 10 ms in a window of 1 s.
        "msec": (100, 10),
    }
    for unit, (factor, true) in values.items():
        before = ["1", "Metal factor", unit, "0.1 1"]
        write(path, flat, END, before=before, more=f" {factor!r}")
        line = wx.read_ert(path)
        np.testing.assert_allclose(line.data["chargeability"], true)
        assert "metal factor was changed" in " ".join(line.log)


def test_the_processing_keeps_what_the_file_says(path, flat):
    end = [*["0"], *GPS, "0 -5.03 7.69", "46 -5.02 7.70"]
    end += [*REGIONS[1:], "0", "0"]
    work = wx.DataProcessor().fit(write(path, flat, end))
    out = work.data_
    assert len(out.known["zones"]) == 2
    work.apply("reverse_line")
    turned = work.data_
    assert turned.known["zones"][0]["x"] == (26, 36)
    assert turned.coordinates["x"].tolist() == [0, 46]
    assert turned.coordinates["longitude"].tolist() == [-5.02, -5.03]


def test_surveyed_electrodes_move_the_known_regions(path, flat):
    line = wx.read_ert(write(path, flat, [*REGIONS, "0", "0"]))
    places = pd.DataFrame({"x": 100 + 1.5 * np.arange(24)})
    moved = line.with_electrodes(places)
    assert moved.known["zones"][0]["x"] == pytest.approx((107.5, 115))


def test_surveys_stored_before_this_version(flat):
    old = object.__new__(type(flat))
    for name, value in vars(flat).items():
        if name not in ("known", "coordinates"):
            setattr(old, name, value)
    half = old.select(np.arange(len(old)) % 2 == 0)
    assert len(half) and not half.known
    assert half.coordinates is None
    assert not old.with_data(phase=1.0).known
