"""Boreholes for water and for ore: tables, checks and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def collars(**change):
    table = {
        "BHID": ["A", "B", "C"],
        "XCOLLAR": [0.0, 100.0, 200.0],
        "YCOLLAR": [0.0, 10.0, 0.0],
        "ZCOLLAR": [300.0, 305.0, 310.0],
        "TD": [40.0, 40.0, 40.0],
        "AZ": [90.0, 0.0, 270.0],
        "DIP": [60.0, 90.0, 45.0],
    }
    return pd.DataFrame(table | change)


def rocks():
    return pd.DataFrame(
        {
            "BHID": ["A", "A", "A", "B", "B", "C"],
            "FROM": [0, 10, 12, 0, 20, 0],
            "TO": [10, 12, 40, 20, 40, 40],
            "rock": [
                *("laterite", "granite", "laterite"),
                *("laterite", "granite", "laterite"),
            ],
        }
    )


def assays():
    start = np.arange(0, 40, 2.0)
    return pd.DataFrame(
        {
            "BHID": np.repeat(["A", "B", "C"], 20),
            "FROM": np.tile(start, 3),
            "TO": np.tile(start + 2, 3),
            "Cu": np.tile(
                np.where((start > 9) & (start < 19), 1, 0.1), 3
            ),
            "Au": 0.5,
        }
    )


@pytest.fixture
def holes():
    return wx.Boreholes(
        {"rocks": rocks(), "assays": assays()}, collars()
    )


def problems(holes, level="error"):
    found = holes.check()
    return list(found["problem"][found["level"] == level])


def test_usual_names_are_read(holes):
    assert holes.names == ["A", "B", "C"] and len(holes) == 3
    assert holes.check().empty
    assert "collars: 'TD' was read as 'length'." in holes.log
    assert repr(holes) == (
        "Boreholes(3 boreholes, 120 m, tables: rocks, assays)"
    )


def test_order_of_the_file_is_kept():
    table = pd.DataFrame(
        {"hole": [10, 10, 9], "depth": [5, 1, 3], "gamma": [2, 1, 3]}
    )
    read = wx.Boreholes(table).tables["layers"]
    assert read["hole"].tolist() == ["10", "10", "9"]
    assert read["gamma"].tolist() == [1, 2, 3]


def test_names_that_became_decimals_are_one_borehole():
    table = pd.DataFrame(
        {"hole": [1.0, 2.0], "depth": [1, 2], "gamma": [3, 4]}
    )
    top = pd.DataFrame({"hole": ["1", "2"]})
    assert wx.Boreholes(table, top).check().empty


def test_values_under_the_limit():
    table = assays().astype({"Cu": object})
    table.loc[0, "Cu"] = "<0,02"
    table.loc[1, "Cu"] = "0,3"
    read = wx.Boreholes({"assays": table}, collars())
    some = read.tables["assays"]
    assert some["Cu"][:2].tolist() == [0.01, 0.3]
    assert (
        some["Cu_limit"][0] == 0.02
        and some["Cu_limit"][1:].isna().all()
    )
    assert "'<0,02'" in read.log[-1] or any(
        "<0,02" in t for t in read.log
    )


@pytest.mark.parametrize(
    ("row", "column", "value", "text"),
    [
        (3, "TO", 5.0, "ends at its start"),
        (3, "FROM", 5.0, "overlaps"),
        (0, "FROM", -1.0, "under 0"),
        (3, "BHID", "Z", "not in the collars"),
        (3, "FROM", np.nan, "depth is missing"),
        (3, "Cu", "abc", "'abc' is not a number"),
    ],
)
def test_errors_of_a_table_are_found(row, column, value, text):
    table = assays().astype({column: object})
    table.loc[row, column] = value
    read = wx.Boreholes({"assays": table}, collars())
    assert any(text in one for one in problems(read))
    with pytest.raises(SurveyError, match="See check"):
        read.intervals("Cu", 0.5)


def test_overlap_with_a_layer_that_is_not_the_last():
    table = pd.DataFrame(
        {"from": [0, 2, 5], "to": [10, 3, 6], "rock": ["a", "b", "c"]}
    ).assign(hole="A")
    assert len(problems(wx.Boreholes(table))) == 2


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"BHID": ["A", "A", "C"]}, "several collars"),
        ({"DIP": [60, 95, 45]}, "more than 90"),
        ({"AZ": [np.nan, 0, 270]}, "no azimuth"),
        ({"TD": [0, 40, 40]}, "not above 0"),
    ],
)
def test_errors_of_the_collars_are_found(change, text):
    read = wx.Boreholes({"assays": assays()}, collars(**change))
    assert any(text in one for one in problems(read))
    with pytest.raises(SurveyError):
        read.place("assays")


def test_warnings_do_not_stop():
    table = assays()
    table.loc[5, "Au"] = -999
    table = table.drop(index=30)
    rock = rocks()
    rock.loc[2, "rock"] = "Laterite"
    top = collars(TD=[40, 30, 40])
    read = wx.Boreholes({"rocks": rock, "assays": table}, top)
    text = " ".join(problems(read, "warning"))
    assert "-999" in text and "under the end" in text
    assert "'Laterite' and 'laterite'" in text
    assert "nothing just above it" in problems(read, "note")
    assert not problems(read)
    assert len(read.place("assays")) == 59


def test_a_far_collar_and_twins():
    top = pd.DataFrame(
        {
            "hole": list("ABCDEF"),
            "easting": [0, 10, 20, 30, 30, 9e6],
            "northing": [0.0, 5, 0, 5, 5, 0],
        }
    )
    read = wx.Boreholes({}, top)
    found = read.check().set_index("hole")["problem"]
    assert "very far" in found["F"] and "same place" in found["E"]


def test_errors_of_the_directions():
    way = pd.DataFrame(
        {
            "hole": ["A", "A", "A", "Z"],
            "depth": [0, 20, 20, 0],
            "azimuth": [90, 180, 90, 0],
            "dip": [60, 60, -60, 90],
        }
    )
    read = wx.Boreholes({"a": assays()}, collars(), way)
    text = " ".join(problems(read))
    for part in ("same depth", "above 0 and others", "not in the"):
        assert part in text
    turned = " ".join(problems(read, "warning"))
    assert "it turns 60 degrees" not in turned  # it is 48 degrees
    assert "it turns" in turned


def test_a_borehole_with_an_error_can_be_left_out():
    table = assays()
    table.loc[3, "FROM"] = 5.0
    read = wx.Boreholes({"assays": table}, collars())
    good = read.select(without=["A"])
    assert good.names == ["B", "C"] and not problems(good)
    assert len(good.intervals("Cu", 0.5)) == 2
    with pytest.raises(ValidationError, match="Did you mean"):
        wx.Boreholes({"a": rocks()}, collars()).select(["AA"])
    with pytest.raises(ValidationError, match="No borehole is left"):
        good.select(without=["B", "C"])


def test_straight_borehole(holes):
    found = holes.locate("A", [0, 40]).iloc[1]
    assert found["easting"] == pytest.approx(20)
    assert found["northing"] == pytest.approx(0, abs=1e-9)
    assert found["down"] == pytest.approx(40 * np.sin(np.radians(60)))
    assert found["elevation"] == pytest.approx(300 - found["down"])
    with pytest.raises(ValidationError, match="ends at 40"):
        holes.locate("A", 60)


def test_curved_borehole_follows_a_circle():
    # A quarter of a circle, from vertical to horizontal.
    radius = 100.0
    dip = np.linspace(90, 0, 10)
    way = pd.DataFrame(
        {
            "hole": "A",
            "depth": radius * np.radians(90 - dip),
            "azimuth": 90.0,
            "dip": dip,
        }
    )
    top = pd.DataFrame(
        {
            "hole": ["A"],
            "easting": [0],
            "northing": [0],
            "elevation": 0,
        }
    )
    table = pd.DataFrame({"hole": "A", "depth": [157.0], "g": [1.0]})
    read = wx.Boreholes(table, top, way)
    angle = np.linspace(0, np.pi / 2, 30)
    found = read.locate("A", radius * angle)
    assert found["easting"].to_numpy() == pytest.approx(
        radius * (1 - np.cos(angle)), abs=0.02
    )
    assert found["down"].to_numpy() == pytest.approx(
        radius * np.sin(angle), abs=0.02
    )


def test_places_agree_with_make_drillholes(holes):
    ore = holes.to_drillholes("Cu")
    placed = holes.place("assays")
    for name in ("easting", "northing", "down"):
        assert placed[name].to_numpy() == pytest.approx(
            ore.samples[name].to_numpy()
        )


def test_join_keeps_the_metres_and_the_metal(holes):
    joined = holes.join()
    long = joined["to"] - joined["from"]
    assert long.sum() == pytest.approx(120)
    table = assays()
    metal = (table["Cu"] * (table["TO"] - table["FROM"])).sum()
    assert (joined["Cu"] * long).sum() == pytest.approx(metal)
    assert joined["Cu"].dtype == float
    inside = joined[(joined["hole"] == "A") & (joined["from"] == 10)]
    assert inside["rock"].tolist() == ["granite"]


def test_join_readings_and_a_missing_table():
    depth = np.arange(0.5, 40)
    gamma = pd.DataFrame({"hole": "A", "depth": depth, "g": depth})
    read = wx.Boreholes({"rocks": rocks(), "gamma": gamma})
    joined = read.join()
    assert joined["g"][:3].tolist() == [5.0, 11.0, 26.0]
    assert joined["g"][3:].isna().all()
    with pytest.raises(ValidationError, match="must have layers"):
        read.join("gamma")


def test_names_shared_by_two_tables():
    other = rocks().assign(rock="x")
    read = wx.Boreholes({"one": rocks(), "two": other})
    assert {"one.rock", "two.rock"} <= set(read.join())
    with pytest.raises(ValidationError, match="'one.rock'"):
        read.find_top("granite")
    assert (
        read.find_top("granite", "one.rock")["top"].notna().sum() == 2
    )


def test_summarize_counts_metres(holes):
    found = holes.summarize("Cu", "rock").set_index("rock")
    assert found["metres"].to_dict() == {
        "laterite": 98.0,
        "granite": 22.0,
    }
    # 2 m of 1 in A, then 20 m of 0.1 in B.
    mean = found.loc["granite", "mean"]
    assert mean == pytest.approx((2 * 1 + 20 * 0.1) / 22)


def test_top_of_a_rock(holes):
    found = holes.find_top("granite").set_index("hole")
    down = np.sin(np.radians(60))
    assert found.loc["A", "top"] == pytest.approx(10 * down)
    assert found.loc["A", "easting"] == pytest.approx(5)
    assert found.loc["B", "top"] == pytest.approx(20)
    assert np.isnan(found.loc["C", "top"])
    assert found.loc["C", "bottom"] == pytest.approx(
        40 * np.sin(np.radians(45))
    )
    # The 2 m of granite in A are a block.
    found = holes.find_top("granite", min_thickness=5)
    assert found["top"].notna().tolist() == [False, True, False]
    with pytest.raises(ValidationError, match="Did you mean"):
        holes.find_top("granit")


def test_a_borehole_without_a_log_says_nothing():
    rock = rocks()[lambda t: t["BHID"] != "C"]
    read = wx.Boreholes({"rocks": rock}, collars())
    assert read.find_top("granite")["hole"].tolist() == ["A", "B"]


def test_places_on_a_line(holes):
    line = [(-50, 0), (150, 0), (150, 100)]
    found = holes.find_top("granite", line=line).set_index("hole")
    assert found.loc["B", "x"] == pytest.approx(150)
    assert found.loc["B", "distance"] == pytest.approx(10)
    assert found.loc["B", "rock_depth"] == pytest.approx(20)
    near = holes.find_top("granite", line=line, max_distance=5)
    assert near["hole"].tolist() == ["A"]
    with pytest.raises(ValidationError, match="needs `line`"):
        holes.find_top("granite", max_distance=5)


def test_tables_for_the_other_methods(holes):
    wx.interpretation.check_boreholes(holes.to_layers())
    plan = wx.make_survey(n_electrodes=24, spacing=5)
    mesh = wx.Mesh2D.from_survey(plan)
    rho = np.where(mesh.box(depth=(6, np.inf)), 3000, 100)
    line = wx.ERT().fit(
        wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
    )
    log = pd.DataFrame(
        {
            "hole": ["F1", "F1"],
            "from": [0, 6],
            "to": [6, 20],
            "rock": ["laterite", "granite"],
        }
    )
    top = pd.DataFrame({"hole": ["F1"], "easting": 60, "northing": 1})
    found = wx.Boreholes(log, top).find_top(
        "granite", line=[(0, 0), (115, 0)]
    )
    refined = line.refine(boreholes=found, rock=3000)
    assert refined is not None
    block = wx.make_block(
        {
            "L1": (line, [(0, 0), (115, 0)]),
            "L2": (line, [(0, 20), (115, 20)]),
        },
        cell=5,
    )
    bodies = wx.TargetBodies(resistivity=(800, None))
    bodies.fit(block, boreholes=found)
    assert bodies.boreholes_["top"].tolist() == [6]


def test_rich_intervals(holes):
    found = holes.intervals("Cu", 0.5).set_index("hole")
    assert found.loc["A", ["from", "to"]].tolist() == [10, 20]
    assert found["Cu"].tolist() == [1, 1, 1]
    assert found["Au"].tolist() == pytest.approx([0.5] * 3)
    assert holes.intervals("Cu", 0.5, min_length=11).empty
    ore = holes.to_drillholes("Cu").intervals(0.5)
    assert found["from"].tolist() == ore["from"].tolist()


def test_true_thickness(holes):
    # Flat layers: the vertical thickness. B is vertical.
    flat = holes.intervals("Cu", 0.5, strike=0, dip=0)
    fall = np.radians([60, 90, 45])
    assert flat["true_thickness"].to_numpy() == pytest.approx(
        10 * np.sin(fall)
    )
    # A goes east at 60 degrees. A body that falls to the west at 30
    # degrees is at a right angle to it. One that falls to the east at
    # 60 degrees contains it.
    west = holes.intervals("Cu", 0.5, strike=180, dip=30)
    assert west["true_thickness"][0] == pytest.approx(10)
    east = holes.intervals("Cu", 0.5, strike=0, dip=60)
    assert east["true_thickness"][0] == pytest.approx(0, abs=1e-9)
    with pytest.raises(ValidationError, match="both"):
        holes.intervals("Cu", 0.5, dip=10)


def test_ground_without_a_sample_has_no_metal():
    table = assays().iloc[:20].drop(index=6)
    read = wx.Boreholes({"assays": table})
    found = read.intervals("Cu", 0.5)
    assert found["Cu"][0] == pytest.approx(0.8)
    assert found["assayed"][0] == pytest.approx(0.8)
    apart = read.intervals("Cu", 0.5, max_gap=1)
    assert apart["metres"].tolist() == [2, 6]


def test_core_quality():
    runs = pd.DataFrame(
        {
            "hole": "A",
            "from": np.arange(0, 40, 2.0),
            "to": np.arange(2, 42, 2.0),
            "TCR": np.linspace(60, 100, 20),
            "RQD": 80.0,
        }
    )
    grade = runs[["hole", "from", "to"]].assign(Cu=runs["TCR"] / 100)
    read = wx.Boreholes({"runs": runs, "assays": grade})
    found = read.core_quality("TCR", "RQD", grade="Cu").iloc[-1]
    assert found["hole"] == "all" and found["rock"] == "good"
    assert found["recovery"] == pytest.approx(80)
    assert found["poor"] == pytest.approx(0.75)
    assert found["correlation"] == pytest.approx(1)
    assert found["grade_good"] > found["grade_poor"]


def well():
    tubes = pd.DataFrame(
        {
            "hole": "F1",
            "from": [0, 0, 30, 36, 50],
            "to": [10, 30, 36, 50, 56],
            "part": [
                "casing",
                "casing",
                "crépine",
                "casing",
                "screen",
            ],
            "diameter": [200, 125, 125, 125, 125],
        }
    )
    inflows = pd.DataFrame(
        {"hole": "F1", "depth": [33, 45], "flow": [3.0, 1.0]}
    )
    fill = pd.DataFrame(
        {
            "hole": "F1",
            "from": [0, 5],
            "to": [5, 60],
            "fill": ["cement", "gravel"],
        }
    )
    rock = pd.DataFrame(
        {"hole": "F1", "from": [0], "to": [60], "rock": ["granite"]}
    )
    top = pd.DataFrame({"hole": ["F1"], "NS": [32.0], "length": 60})
    return wx.Boreholes(
        {
            "construction": tubes,
            "inflows": inflows,
            "fill": fill,
            "rocks": rock,
        },
        top,
    )


def test_screens_against_inflows():
    holes = well()
    assert not problems(holes)  # a tube inside another is right
    found = holes.check_screens().iloc[0]
    assert found["screen"] == 12 and found["open"] == 1
    assert found["share"] == pytest.approx(0.75)
    assert found["missed"] == "45"
    assert found["above_water"] == pytest.approx(2)
    with pytest.raises(ValidationError, match="tubes inside"):
        holes.join("construction", "rocks")


def test_technical_sheet():
    test = wx.PumpingTest().fit(
        pd.DataFrame(
            {
                "time": [1, 3, 10, 30, 100, 300],
                "drawdown": [0.17, 0.42, 0.75, 1.07, 1.43, 1.77],
            }
        ),
        pumping_rate=6,
        radius=20,
    )
    figure = well().plot_well(test=test, info={"Village": "Kadiola"})
    figure.canvas.draw()
    texts = [t.get_text() for ax in figure.axes for t in ax.texts]
    assert "Kadiola" in texts and "Transmissivity" in texts
    assert "33 m\n3 m3/h" in texts
    names = [
        t.get_text() for t in figure.axes[-1].get_legend().get_texts()
    ]
    assert {"granite", "crépine", "cement", "inflow"} <= set(names)


def test_figure_of_a_log(holes):
    figure = holes.plot(
        "A",
        ["rock", "Cu", "Au"],
        bars="Cu",
        log=["Au"],
        cutoffs={"Cu": 0.5},
        units={"Cu": "%"},
        names="both",
        limits=(5, 30),
        step=5,
    )
    figure.canvas.draw()
    rock, copper, gold = figure.axes[:3]
    assert rock.get_ylim() == (30, 5)
    assert copper.get_title() == "Cu\n(%)"
    assert gold.get_xscale() == "log"
    names = [t.get_text() for t in rock.texts]
    assert names == ["laterite", "granite", "laterite"]
    red = [p for p in copper.patches if p.get_facecolor()[0] > 0.7]
    assert red


def test_vertical_depths(holes):
    ax = holes.plot("A", ["rock"], vertical=True).axes[0]
    assert ax.get_ylim()[0] == pytest.approx(40 * np.sin(np.pi / 3))
    assert ax.get_ylabel() == "Vertical depth (m)"


def test_colors_are_the_same_in_all_boreholes(holes):
    def color(hole):
        figure = holes.plot(hole, ["rock"], colors={"granite": "red"})
        return {
            t.get_text(): p.get_facecolor()
            for t, p in zip(
                figure.axes[-1].get_legend().get_texts(),
                figure.axes[-1].get_legend().legend_handles,
                strict=True,
            )
        }

    one, two = color("A"), color("C")
    assert one["laterite"] == two["laterite"]
    assert one["granite"][:3] == (1, 0, 0)


def test_no_two_rocks_share_a_color():
    words = [f"sandstone {i}" for i in range(6)] + list("abcdefgh")
    table = pd.DataFrame(
        {
            "hole": "A",
            "from": np.arange(14),
            "to": np.arange(14) + 1,
            "rock": words,
        }
    )
    read = wx.Boreholes(table)
    paints = read._paint([("layers", "rock")], None, True)
    colors = [p.color for p in paints["layers", "rock"].values()]
    assert len(set(colors)) == 14


@pytest.mark.parametrize(
    "wrong",
    [
        {"patterns": {"granite": "stars"}},
        {"names": "left"},
        {"limits": (30, 5)},
        {"height": 0},
        {"columns": ["lead"]},
    ],
)
def test_wrong_options_of_the_figure(holes, wrong):
    with pytest.raises(ValidationError):
        holes.plot("A", **wrong)


def test_boreholes_along_a_line(holes):
    line = [(0, 0), (200, 0)]
    ax = holes.plot_line(line, stretch=1, title="Section")
    ax.figure.canvas.draw()
    assert ax.get_title(loc="left") == "Section"
    assert len(ax.patches) == 6
    # A goes to the east, so its end is 20 m farther.
    corners = np.vstack([p.get_xy() for p in ax.patches[:3]])
    half = 0.03 * np.ptp(ax.get_xlim()) / 2
    assert corners[:, 0].max() == pytest.approx(20 + half, abs=1)
    with pytest.raises(ValidationError, match="near this line"):
        holes.plot_line([(0, 900), (9, 900)], max_distance=10)
    low = wx.Boreholes(
        {"rocks": rocks()}, collars().drop(columns="ZCOLLAR")
    )
    with pytest.raises(ValidationError, match="flat=True"):
        low.plot_line(line)
    assert low.plot_line(line, flat=True).get_ylabel() == "Depth (m)"


def test_other_names_of_the_rocks(holes):
    new = holes.rename("rock", {"granite": "granodiorite"})
    assert "granodiorite" in set(new.tables["rocks"]["rock"])
    assert "granodiorite" not in set(holes.tables["rocks"]["rock"])
    assert "laterite" in new.log[-1]
    with pytest.raises(ValidationError, match="Did you mean"):
        holes.rename("rock", {"granit": "x"})


def test_your_names_of_the_columns():
    table = rocks().rename(columns={"BHID": "Trou n", "rock": "Lito"})
    names = {"Trou n": "hole", "Lito": "rock"}
    read = wx.Boreholes(table, columns=names)
    assert "rock" in read.tables["layers"]
    with pytest.raises(ValidationError, match="no table has it"):
        wx.Boreholes(table, columns=names | {"zz": "hole"})
    with pytest.raises(SurveyError, match="needs a column 'hole'"):
        wx.Boreholes(table)


def test_real_boreholes_of_hongliu():
    table = wx.datasets.load_hongliu()
    read = wx.Boreholes({"logs": table})
    assert read.check().empty and len(read) == 11
    found = read.summarize("resistivity", "strata")
    assert found["metres"].sum() == pytest.approx(
        (table["depth_bottom"] - table["depth_top"]).sum()
    )
    coal = found.set_index("strata")["mean"]
    # The coal resists more than the mudstone, as in the paper.
    assert coal["coal"] > coal["mudstone"]


def controls(**change):
    table = {
        "kind": ["CRM"] * 4 + ["Blank"] * 2 + ["duplicate"] * 2,
        "value": [0.5, 0.52, 0.545, 0.58, 0.01, 0.2, 1.1, 2.0],
        "expected": [0.5] * 4 + [None] * 2 + [1.0, 1.0],
        "deviation": [0.02] * 4 + [None] * 4,
    }
    return pd.DataFrame(table | change)


def test_control_samples():
    control = wx.AssayControl(controls(), limit=0.01)
    assert control.samples["failed"].tolist() == [
        *(False, False, False, True),
        *(False, True),
        *(False, True),
    ]
    found = control.summary
    assert found["failed"].tolist() == [1, 1, 1]
    assert found.loc["standard", "error"] == pytest.approx(7.25)
    # Root of the mean of the squared coefficients of variation.
    pairs = np.array([[1.1, 1.0], [2.0, 1.0]])
    part = pairs.std(axis=1, ddof=1) / pairs.mean(axis=1)
    assert found.loc["duplicate", "error"] == pytest.approx(
        100 * np.sqrt((part**2).mean())
    )
    assert len(control.plot().axes) == 3


def test_a_machine_that_moves():
    table = controls(value=[0.545, 0.545, 0.455, 0.5, 0, 0, 1, 1])
    control = wx.AssayControl(table, limit=0.01)
    assert control.samples["failed"][:4].tolist() == [
        *(False, True, False, False),
    ]


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"kind": ["gold"] * 8}, "not a kind"),
        ({"deviation": None}, "needs its 'deviation'"),
        ({"value": ["x"] * 7 + [1]}, "'value'"),
    ],
)
def test_wrong_control_samples(change, text):
    with pytest.raises((SurveyError, ValidationError), match=text):
        wx.AssayControl(controls(**change), limit=0.01)


def test_figures_go_in_a_window():
    from matplotlib.figure import Figure

    table = pd.DataFrame(
        {"hole": "F1", "from": [0, 10], "to": [10, 40]}
    ).assign(rock=["clay", "granite"])
    tubes = pd.DataFrame(
        {"hole": "F1", "from": [0, 20], "to": [20, 40]}
    ).assign(part=["casing", "screen"])
    holes = wx.Boreholes({"rocks": table, "construction": tubes})
    controls = pd.DataFrame(
        {"kind": "blank", "value": [0.01, 0.2], "expected": 0.0}
    )
    control = wx.AssayControl(controls, limit=0.01)
    for draw in (holes.plot, holes.plot_well, control.plot):
        mine = Figure(figsize=(12, 5))
        assert draw(figure=mine) is mine
        assert mine.axes
        assert tuple(mine.get_size_inches()) == (12, 5)


def runs(**change):
    """Four runs of 2 m: soil, broken rock, then two good runs."""
    table = {
        "hole": "S1",
        "from": [0.0, 2, 4, 6],
        "to": [2.0, 4, 6, 8],
        "rock": ["soil", "granite", "granite", "granite"],
        "recovery": [1.0, 1.8, 2.0, 1.9],
        "RQD": [0.0, 0.2, 1.8, 1.5],
        "fractures": [np.nan, 24, 4, 6],
    }
    return pd.DataFrame(table | change)


def test_describe_core():
    load = pd.DataFrame(
        {"hole": "S1", "depth": [2.5, 3.5, 4.0], "Is50": [1.0, 3, 5]}
    )
    read = wx.Boreholes({"core": runs(), "load": load})
    found = read.describe_core(
        *("recovery", "RQD"),
        fractures="fractures",
        point_load="Is50",
        factor=20,
        unit="m",
    )
    assert found["recovery"].tolist() == pytest.approx(
        [50, 90, 100, 95]
    )
    assert found["rqd"].tolist() == pytest.approx([0, 10, 90, 75])
    names = ["very poor", "very poor", "excellent", "good"]
    assert found["rqd_class"].tolist() == names
    assert found["fractures_per_m"][1:].tolist() == [12, 2, 3]
    # A reading at a limit belongs to the run under it.
    assert found["strength"][1:3].tolist() == [40, 100]
    assert found["strength_class"][1] == "medium strong"
    assert found["strength_class"].isna().tolist() == [
        *(True, False, False, True)
    ]
    assert found["rock"][3] == "granite"
    again = wx.Boreholes(found).describe_core("recovery", "rqd")
    assert again["rqd"].equals(found["rqd"])


def test_strength_in_layers():
    hard = pd.DataFrame(
        {
            "hole": "S1",
            "from": [2.0, 3.5],
            "to": [3.5, 8],
            "UCS": [20, 60],
        }
    )
    read = wx.Boreholes({"core": runs(), "hard": hard})
    found = read.describe_core(strength="UCS")["strength"]
    assert np.isnan(found[0])
    assert found[1:].tolist() == pytest.approx([30, 60, 60])


def test_wrong_core():
    read = wx.Boreholes({"core": runs(), "rocks": runs(UCS=3.0)})
    with pytest.raises(ValidationError, match="not both"):
        read.describe_core(
            "core.recovery", strength="UCS", point_load="UCS"
        )
    with pytest.raises(ValidationError, match="same runs"):
        read.describe_core("core.recovery", "rocks.RQD")
    with pytest.raises(ValidationError, match="no numbers"):
        read.describe_core("core.rock")
    with pytest.raises(ValidationError, match="Give the limits"):
        read.find_sound_rock()
    with pytest.raises(ValidationError, match="must be a number"):
        read.find_sound_rock({"core.RQD": np.nan})


def test_rqd_over_the_recovery():
    wrong = runs(RQD=[0.0, 1.9, 1.8, 1.5])
    found = wx.Boreholes(wrong).check()
    assert found["depth"].tolist() == [2]
    assert "more than the core recovery" in found["problem"][0]
    assert wx.Boreholes(runs()).check().empty


def test_sound_rock():
    good = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 1])
    table = pd.DataFrame(
        {
            "hole": "S1",
            "from": np.arange(10.0),
            "to": np.arange(1, 11.0),
            "RQD": good * 80.0,
        }
    )
    read = wx.Boreholes(table)
    # The run at 1 m is alone, so it can be a boulder.
    found = read.find_sound_rock().iloc[0]
    assert found["top"] == 4 and found["bottom"] == 10
    assert found["sound"] == 5
    assert found["waste"] == pytest.approx(1 / 6)
    assert read.find_sound_rock(max_gap=0)["top"][0] == 7
    assert read.find_sound_rock(min_length=1)["top"][0] == 1
    # The end of the borehole is in the good rock.
    assert read.find_sound_rock(min_length=30)["top"][0] == 4
    none = read.find_sound_rock({"RQD": 90})
    assert np.isnan(none["top"][0]) and none["bottom"][0] == 10
    assert none["sound"][0] == 0


def test_sound_rock_with_the_laboratory():
    core = runs(RQD=[0.0, 80, 80, 80])
    wear = pd.DataFrame(
        {
            "hole": "S1",
            "from": [2.0, 4],
            "to": [4.0, 6],
            "LA": [40, 20],
        }
    )
    read = wx.Boreholes({"core": core, "tests": wear})
    limits = {"RQD": 25}, {"LA": 30}
    strict = read.find_sound_rock(*limits, min_length=2)
    assert strict["top"][0] == 4 and strict["sound"][0] == 2
    free = read.find_sound_rock(*limits, optional="LA")
    assert free["top"][0] == 4 and free["sound"][0] == 4
    # An unknown RQD does not become good, and nor does no test.
    core["RQD"] = [0.0, 80, 80, np.nan]
    read = wx.Boreholes({"core": core, "tests": wear})
    free = read.find_sound_rock(*limits, min_length=2, optional="LA")
    assert free["top"][0] == 4 and free["sound"][0] == 2
    free = read.find_sound_rock(
        *limits, min_length=1, optional=["RQD", "LA"]
    )
    assert free["sound"][0] == 2
    with pytest.raises(ValidationError, match="has no limit"):
        read.find_sound_rock(*limits, optional="MDE")


def test_sound_rock_of_an_inclined_borehole():
    place = pd.DataFrame(
        {
            "hole": ["S1"],
            "easting": [100.0],
            "northing": [50.0],
            "azimuth": [90.0],
            "dip": [30.0],
        }
    )
    read = wx.Boreholes(runs(RQD=[0.0, 0, 80, 80]), place)
    found = read.find_sound_rock().iloc[0]
    assert found["top"] == pytest.approx(2)
    assert found["easting"] == pytest.approx(
        100 + 4 * np.cos(np.pi / 6)
    )
    # The metres and the waste stay those of the core.
    assert found["sound"] == 4 and found["waste"] == 0


def test_granites_of_ivory_coast():
    """Yapo (2024), table XXI, with the limits of the LBTP."""
    table = pd.DataFrame(
        [
            ("Grobiassoumé", 0, 5, 38, np.nan),
            ("Grobiassoumé", 5, 10, 37, np.nan),
            ("Gbamakro", 0, 5, 34, 10),
            ("Gbamakro", 5, 10, 31, 7),
            ("Kobadjan", 0, 5, 34, 11),
            ("Kobadjan", 5, 10, 32, 10),
        ],
        columns=["hole", "from", "to", "LA", "MDE"],
    )
    read = wx.Boreholes(table)
    found = read.find_sound_rock(
        most={"LA": 35, "MDE": 10}, optional="MDE"
    )
    assert np.isnan(found["top"][0])
    assert found["top"][1:].tolist() == [0, 5]
    strict = read.find_sound_rock(most={"LA": 40, "MDE": 10})
    assert np.isnan(strict["top"][0])
