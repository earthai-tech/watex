"""The ``watex`` command, and the examples of its pages."""

import re
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.cli import main
from watex.cli._main import METHODS, OTHERS

DOCS = Path(__file__).parent.parent / "docs" / "source"
FILES = DOCS / "app" / "data"


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(line):
    return main(shlex.split(line))


@pytest.mark.parametrize("name", [*METHODS, *OTHERS])
def test_help(name, capsys):
    assert run(f"{name} --help") == 0
    assert "usage: watex" in capsys.readouterr().out


def test_each_method_has_a_command():
    names = {name for name, _ in METHODS.values()} - {""}
    methods = wx.show_plugins("method").query("package == 'watex'")
    assert set(methods.index) == names


def test_same_result_as_python(capsys):
    assert run("example gbalo line.csv --line 3") == 0
    code = run(
        "erp line.csv --constraints 360=road --constraints 420 "
        "--buffer 20 --method watex1 --table out.csv --figure out.png"
    )
    assert code == 0
    erp = wx.ResistivityProfiling(
        constraints={360: "road", 420: ""}, buffer=20, method="watex1"
    ).fit("line.csv")
    # The command writes its long notes on several lines.
    printed = " ".join(capsys.readouterr().out.split())
    assert " ".join(str(erp.summary()).split()) in printed
    table = pd.read_csv("out.csv")
    pd.testing.assert_frame_equal(
        table, erp.to_frame(), check_dtype=False
    )
    assert Path("out.png").stat().st_size > 1000


def test_section_with_views():
    code = run(
        f'ert "{FILES / "village_line.csv"}" --max-iter 1 '
        f'--topography "{FILES / "village_topography.csv"}" '
        "--view measured,section --stations "
        "--figure out.png --table out.csv"
    )
    assert code == 0
    table = pd.read_csv("out.csv")
    assert {"x", "depth", "elevation", "resistivity"} <= set(table)
    assert len(table) > 100


def test_leak_of_a_landfill(capsys):
    assert run("example madf line.csv") == 0
    line = "madf line.csv --source measured --random-state 0"
    assert run(f"{line} --threshold cost --cost 1,20") == 0
    found = capsys.readouterr().out
    assert "n_anomalies" in found
    assert "depth_from" in found
    code = run(f"{line} --threshold 0.5 --smooth 1 --figure a.png")
    assert code == 0
    assert "threshold    0.5" in capsys.readouterr().out
    assert run(f"{line} --cost 1") == 2


def test_leachate_with_wells(capsys):
    assert run("example target line.csv --part line") == 0
    assert run("example target wells.csv --part wells") == 0
    line = "target line.csv --resistivity ,8 --polarization 15,"
    assert run(f"{line} --view all --figure a.png") == 0
    found = capsys.readouterr().out
    assert "n_zones   1" in found
    assert "Usual limits" not in found
    assert run("target line.csv --wells wells.csv") == 0
    assert "predicted by the others" in capsys.readouterr().out
    assert run("target line.csv --resistivity 8") == 2


def test_water_of_a_waste(capsys):
    assert run("example water-content line.csv --part line") == 0
    assert run("example water-content s.csv --part samples") == 0
    line = "water-content line.csv --random-state 0"
    assert run(line) == 1
    assert "--water-resistivity" in capsys.readouterr().err
    line += " --water-resistivity 0.4,0.7"
    assert run(f"{line} --temperature 25 --figure a.png") == 0
    assert "height" in capsys.readouterr().out
    assert run(f"{line} --samples s.csv --table out.csv") == 0
    assert "predicted by the others" in capsys.readouterr().out
    assert {"low", "high"} <= set(pd.read_csv("out.csv"))
    assert run("water-content line.csv --water-resistivity a") == 2


def test_polarization_and_temperature_between_dates(capsys):
    assert run("example target line.csv --part line") == 0
    table = "date,depth,temperature\nA,0,5\nA,9,10\nB,0,25\nB,9,10\n"
    Path("heat.csv").write_text(table, encoding="utf8")
    line = "timelapse A=line.csv B=line.csv --max-iter 1"
    code = run(
        f"{line} --ip --temperatures heat.csv --view ip_change "
        "--figure a.png"
    )
    assert code == 0
    assert run(f"{line} --view ip_change --figure a.png") == 1


def test_changes_between_dates():
    line = FILES / "village_line.csv"
    code = run(
        f'timelapse "March={line}" "June={line}" --max-iter 1 '
        "--table out.csv"
    )
    assert code == 0
    assert "June" in pd.read_csv("out.csv")
    assert run(f'timelapse "{line}"') == 2


def test_pumping_and_yield(capsys):
    pd.DataFrame(
        {
            "minutes": [1, 3, 10, 30, 100, 300],
            "drawdown": [0.17, 0.42, 0.75, 1.07, 1.43, 1.77],
        }
    ).to_csv("test.csv", index=False)
    code = run(
        "pumping test.csv --pumping-rate 6 --columns minutes=time "
        "--available-drawdown 2 --years 5"
    )
    assert code == 0
    test = wx.PumpingTest().fit(
        "test.csv", pumping_rate=6, columns={"minutes": "time"}
    )
    flow = test.long_term_yield(available_drawdown=2, years=5)
    out = capsys.readouterr().out
    assert f"Flow for 5 years: {flow:.3g} m3/h" in out


def test_water_and_treatment(capsys):
    pd.DataFrame({"site": ["F3"], "F": [3.0]}).to_csv(
        "lab.csv", index=False
    )
    code = run(
        "water lab.csv --treatment home --limits fluoride=1 "
        "--table out.xlsx"
    )
    assert code == 0
    assert "activated alumina" in capsys.readouterr().out
    assert Path("out.xlsx").exists()


def test_treatment_plant(capsys):
    assert run("example plant plant") == 0
    jars, records = "plant/jar_tests.csv", "plant/records.csv"
    assert run(f"jar-tests {jars} --table doses.csv") == 0
    assert "try less" in capsys.readouterr().out
    assert len(pd.read_csv("doses.csv")) > 80
    code = run(
        f"plant-sensors {records} --samples plant/samples.csv "
        "--limits turbidity=0,1000 --table clean.csv"
    )
    assert code == 0
    assert "saturated" in capsys.readouterr().out
    code = run(
        f"dose {jars} --features ph --limits 3,80 "
        "--water clean.csv --table advice.csv --figure advice.png"
    )
    assert code == 0
    assert "last jar test" in capsys.readouterr().out
    advice = pd.read_csv("advice.csv")
    advisor = wx.DoseAdvisor(features=["ph"], limits=(3, 80))
    found = advisor.fit(jars).advise("clean.csv")
    assert advice["dose"].sum() == pytest.approx(found["dose"].sum())
    assert advice["dose"].max() <= 80
    assert run(f"flood-forecast {records} --ahead 4h") == 0
    assert "stays as now" in capsys.readouterr().out
    assert run(f"check dose {jars}") == 0


def test_water_of_a_mine(capsys):
    assert run("example mine-water mine") == 0
    samples = "mine/samples.csv"
    code = run(
        f"water-source {samples} --wet-months 5,6,7,10,11 "
        "--table plan.csv --figure source.png"
    )
    assert code == 0
    assert "arsenic" in set(pd.read_csv("plan.csv")["substance"])
    assert run(f"water {samples} --uses --table uses.csv") == 0
    assert "livestock" in set(pd.read_csv("uses.csv")["use"])
    capsys.readouterr()
    assert run(f"treatment-train {samples} --table trains.csv") == 0
    assert "No step of WATex removes lead" in capsys.readouterr().out
    steps = pd.read_csv("trains.csv")["steps"][0]
    assert steps.endswith("chlorination")
    code = main(
        [
            *("treatment-train", samples, "--figure", "train.png"),
            *("--steps", "coagulation and filtration"),
            *("--steps", "chlorination"),
        ]
    )
    assert code == 0
    assert "not enough" in capsys.readouterr().out
    assert run(f"treatment-train {samples} --figure a.png") == 2
    batches = "batches mine/batches.csv --table gate.csv"
    assert run(f"{batches} --needed e_coli --needed arsenic") == 0
    assert "no arsenic" in capsys.readouterr().out
    assert len(pd.read_csv("gate.csv")) == 365
    field = f"irrigation {samples} --flow 100 --area 2 --crop maize"
    assert run(field) == 0
    assert "above a limit" in capsys.readouterr().out
    cost = "service-cost mine/costs.csv --capacity 700"
    assert run(f"{cost} --load 0.5,0.8,1 --figure cost.png") == 0
    assert "break_even" in capsys.readouterr().out


def test_pit_has_no_file(capsys):
    pit = "pit-inflow --radius 150 --depth 50 --recharge 100"
    code = run(f"{pit} --conductivity 3e-7,3e-6 --well 400")
    assert code == 0
    assert "falls by 7.1" in capsys.readouterr().out
    assert run(f"{pit} --conductivity 1e-6 --flow 900") == 0
    assert "measured flow" in capsys.readouterr().out
    assert run(f"{pit} --conductivity fast") == 2


def test_station_that_measures_a_water(capsys):
    assert run("example station st") == 0
    watch = "water-watch st/records.csv --visits st/visits.csv"
    code = run(
        f"{watch} --limits turbidity=400 --limits ph=6,9 "
        "--events st/events.csv --samples st/samples.csv "
        "--rules rules.json --table alerts.csv --figure watch.png"
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "limit 400" in out
    assert "false_alerts" in out
    assert Path("rules.json").exists()
    assert "orange" in set(pd.read_csv("alerts.csv")["state"])
    assert run(f"{watch} --sms") == 0
    assert "take a sample." in capsys.readouterr().out
    assert run(f"{watch} --samples st/samples.csv") == 2
    probe = "probe-correction st/records.csv"
    assert run(probe) == 2
    assert run(f"{probe} --visits st/visits.csv --table c.csv") == 0
    assert "turbidity" in pd.read_csv("c.csv")
    river = "station-network st/river.csv --visits st/river_visits.csv"
    capsys.readouterr()
    assert run(f"{river} --order S1 --order S2 --order S3") == 0
    assert "S1 to S2" in capsys.readouterr().out
    power = "station-power st/parts.csv --battery 22 --panel 6"
    assert run(f"{power} --figure power.png") == 0
    assert "panel_needed" in capsys.readouterr().out


def test_river_from_the_turbidity_to_the_load(capsys):
    run("example mara river.csv")
    run("example mara-samples samples.csv")
    assert run("flux river.csv") == 1
    assert "--samples FILE" in capsys.readouterr().err
    assert (
        run("turbidity samples.csv --station river.csv --table c.csv")
        == 0
    )
    assert run("flux c.csv --by month --table one.csv") == 0
    assert (
        run(
            "flux river.csv --samples samples.csv --by month "
            "--table two.csv"
        )
        == 0
    )
    one, two = (pd.read_csv(f"{n}.csv") for n in ("one", "two"))
    curve = wx.TurbidityCurve().fit("samples.csv")
    flux = wx.SedimentFlux().fit(curve.transform("river.csv"))
    for table in (one, two):
        assert table["load"].sum() == pytest.approx(
            flux.total_, rel=1e-6
        )


def test_river_with_estimated_values(capsys):
    run("example mara river.csv")
    run("example mara-samples samples.csv")
    run("example mara up.csv --station Emarti")
    table = pd.read_csv("river.csv")
    table["date"] = pd.to_datetime(table["date"])
    table = table[table["date"] >= "2014-06-01"]
    hidden = table["date"].between("2014-10-20", "2014-10-27")
    table.loc[hidden, "turbidity"] = None
    table.to_csv("river.csv", index=False)
    options = "--samples samples.csv --max-gap 10D"
    assert (
        run(
            f"gaps river.csv {options} --stations Emarti=up.csv "
            "--table full.csv"
        )
        == 0
    )
    assert "'Emarti' looks most like" in capsys.readouterr().out
    full = pd.read_csv("full.csv")
    assert {"measured", "estimated"} <= set(full["source"].dropna())
    assert run(f"flux river.csv {options} --complete") == 0
    out = capsys.readouterr().out
    assert out.index("Missing data") < out.index("Flux of susp")
    assert run("example gbalo a.csv --station Emarti") == 2


def test_rank(capsys):
    table = wx.datasets.load_bagoue()
    table[:200].to_csv("known.csv", index=False)
    table[200:210].drop(columns="flow").to_csv("new.csv", index=False)
    code = run(
        "rank known.csv --candidates new.csv --random-state 0 "
        "--features power --features magnitude --table out.csv"
    )
    assert code == 0
    assert list(pd.read_csv("out.csv")["rank"]) == list(range(1, 11))


@pytest.mark.parametrize(
    ("line", "code", "message"),
    [
        ("erp nothing.csv", 1, "nothing.csv"),
        ("erp line.csv --figure out.doc", 2, "--figure needs"),
        ("erp line.csv --table no/out.csv", 2, "does not exist"),
        ("ert line.csv --view section", 2, "--view needs --figure"),
        ("erp line.csv --constraints road", 2, "not a distance"),
        ("erp line.csv --columns rho", 2, "name=value"),
        ("water line.csv --limits nitrate=a", 2, "not a number"),
        ("pumping line.csv", 2, "--pumping-rate"),
        ("example hongliu a.csv --line 2", 2, "has no --line"),
        ("nothing", 2, "invalid choice"),
        ("", 2, "required"),
    ],
)
def test_messages(line, code, message, capsys):
    run("example gbalo line.csv --line 3")
    capsys.readouterr()
    assert run(line) == code
    assert message in capsys.readouterr().err


def test_warnings_are_short(capsys):
    # The whole table joins several lines, so the places jump.
    run("example gbalo lines.csv")
    run("erp lines.csv")
    err = capsys.readouterr().err
    assert all(x.startswith("watex: ") for x in err.splitlines())
    assert "Traceback" not in err


def test_method_of_another_package(capsys, monkeypatch):
    from watex.cli import _main

    monkeypatch.setattr(_main, "_plugins", lambda: {"refraction"})
    monkeypatch.setattr(
        _main, "_class_of", lambda name: wx.ResistivityProfiling
    )
    run("example gbalo line.csv --line 3")
    assert run("refraction line.csv") == 0
    assert run("methods") == 0
    assert "refraction" in capsys.readouterr().out


def test_convert(capsys):
    run("example ip line.csv")
    for name in ("line.dat", "line.ohm", "line.data", "again.csv"):
        assert run(f"convert line.csv {name}") == 0
        assert wx.read_ert(name).data["chargeability"].max() > 10
    assert run("convert line.csv line.obs") == 0
    assert "not hold the chargeability" in capsys.readouterr().err
    assert run("convert line.csv line.txt") == 1
    assert run("convert line.csv no_folder/line.dat") == 2
    assert run("convert line.csv line.ohm --site") == 1
    assert run("convert line.csv a.ohm --site --line 2") == 2
    plan = wx.make_site_survey(rows=3, columns=5, spacing=2)
    site = plan.with_data(resistivity=np.full(len(plan), 50.0))
    wx.write_ert(site, "site.dat")
    assert run("convert --site site.dat site.ohm") == 0
    assert len(wx.read_ert3d("site.ohm")) == len(site)


def test_python_m_watex():
    done = subprocess.run(
        [sys.executable, "-m", "watex", "--version"],
        capture_output=True,
        text=True,
        cwd=DOCS.parent.parent,
    )
    assert done.stdout.strip() == f"watex {wx.__version__}"


@pytest.mark.parametrize(
    "page", sorted((DOCS / "cli").rglob("*.rst")), ids=lambda p: p.stem
)
def test_examples_of_the_pages(page, capsys):
    text = page.read_text(encoding="utf8")
    blocks = re.findall(
        r"^\.\. code-block:: console\n\n((?:   .*\n|\n)+)",
        text,
        flags=re.MULTILINE,
    )
    script = runpy.run_path(
        str(DOCS.parent / "scripts" / "generate_cli.py")
    )
    script["write_files"](text, ".")
    for part in "\n".join(blocks).split("   $ ")[1:]:
        line, _, wanted = part.partition("\n")
        assert line.startswith("watex ")
        code = run(line.removeprefix("watex "))
        assert (code != 0) == ("watex: error:" in wanted), line
        printed = capsys.readouterr()
        # A terminal shows both in the order in which they came.
        first = wanted.lstrip().startswith("watex: warning:")
        found = (
            printed.err + printed.out
            if first
            else printed.out + printed.err
        )
        # Boosted trees change with scikit-learn. In a forecast, one
        # flood of 20 can then be seen or not.
        trees = {
            "flux": 0.06,
            "contaminants": 0.06,
            "flood_forecast": 0.1,
        }
        near = trees.get(page.stem, 0.03)
        assert_same_words(found.split(), wanted.split(), line, near)


def to_number(word):
    """Read a number, also an error such as x1.28."""
    word = word.strip(",").removeprefix("x")
    return float(re.sub(r",(?=\d{3}\b)", "", word))


def assert_same_words(found, wanted, line, rel=0.03):
    """Another version of SciPy can change the last digits."""
    assert len(found) == len(wanted), line
    for a, b in zip(found, wanted, strict=True):
        try:
            near = pytest.approx(to_number(b), rel=rel, abs=0.03)
            same = to_number(a) == near
        except ValueError:
            same = a == b
        assert same or a == b, f"{line}: {a} instead of {b}"


def test_each_command_has_a_page():
    pages = {p.stem for p in (DOCS / "cli").rglob("*.rst")}
    names = {n.replace("-", "_") for n in [*METHODS, *OTHERS]}
    assert names < pages


@pytest.mark.parametrize("name", ["sp", "step-test", "water"])
def test_simulated_examples(name):
    assert run(f"example {name} file.csv") == 0
    assert run(f"example {name} other.xlsx") == 0
    table = pd.read_csv("file.csv")
    assert not table.isna().any(axis=None)
    pd.testing.assert_frame_equal(
        table, pd.read_excel("other.xlsx"), check_dtype=False
    )


def test_messages_name_the_options(capsys):
    run("example pumping test.csv")
    assert run("pumping test.csv --pumping-rate 6") == 1
    assert "--static-level" in capsys.readouterr().err
    assert run("erp test.csv") == 1
    assert '--columns "your column=' in capsys.readouterr().err
    assert run("example ert line.csv --date May") == 2


def test_parts_of_bagoue(capsys):
    run("example bagoue known.csv --part known")
    run("example bagoue new.csv --part new")
    known, new = pd.read_csv("known.csv"), pd.read_csv("new.csv")
    assert (len(known), len(new)) == (411, 20)
    assert "flow" in known and "flow" not in new
    assert not set(known["borehole"]) & set(new["borehole"])


def test_water_without_problem(capsys):
    pd.DataFrame({"site": ["F1"], "F": [0.4]}).to_csv(
        "lab.csv", index=False
    )
    assert run("water lab.csv --treatment home") == 0
    assert "No treatment is needed" in capsys.readouterr().out


def test_collect_and_rank_a_campaign(capsys):
    assert run("example campaign bagoue") == 0
    line = "collect sites.csv --erp bagoue/profiles/*.csv "
    assert run(line + "--sites bagoue/places.csv --method watex1") == 0
    sites = pd.read_csv("sites.csv").set_index("site")
    assert list(sites.index) == [f"Village_{x}" for x in "ABCD"]
    known = wx.ResistivityProfiling(method="watex1")
    known.fit("bagoue/profiles/Village_A.csv")
    assert sites.loc["Village_A", "power"] == known.power_
    assert "geology" in sites
    features = "--features power --features magnitude"
    assert (
        run(f"rank bagoue/known.csv --candidates sites.csv {features}")
        == 0
    )
    assert "Village_A" in capsys.readouterr().out


def test_collect_with_other_names(capsys):
    run("example gbalo line.csv --line 3")
    table = pd.read_csv("line.csv")[["station", "resistivity"]]
    table.to_csv("A.csv", index=False)
    table.set_axis(["Point", "R1"], axis=1).to_csv(
        "B.csv", index=False
    )
    capsys.readouterr()
    assert run("collect sites.csv --erp A.csv B.csv") == 1
    err = capsys.readouterr().err
    assert '--erp-columns "your column=' in err
    names = "--erp-columns Point=station --erp-columns R1=resistivity"
    assert run(f"collect sites.csv --erp B.csv {names}") == 0
    assert len(pd.read_csv("sites.csv")) == 1


@pytest.mark.parametrize(
    ("line", "code", "message"),
    [
        ("collect sites.csv", 2, "--erp, of --ves"),
        ("collect sites.doc --erp A.csv", 2, "TABLE"),
        ("collect sites.csv --erp no/*.csv", 1, "No file matches"),
        ("sp-section line.csv", 2, "is required"),
        ("hydraulic-section line.csv", 2, "is required"),
    ],
)
def test_messages_of_several_files(line, code, message, capsys):
    assert run(line) == code
    assert message in capsys.readouterr().err


def test_sites_without_a_row(capsys):
    run("example campaign bagoue")
    places = pd.read_csv("bagoue/places.csv")
    places.iloc[1:].to_csv("places.csv", index=False)
    line = "collect sites.csv --erp bagoue/profiles/*.csv --sites "
    assert run(line + "places.csv") == 0
    assert "does not have Village_A" in capsys.readouterr().err
    places.rename(columns={"site": "village"}).to_csv(
        "places.csv", index=False
    )
    assert run(line + "places.csv") == 1
    assert "no column 'site'" in capsys.readouterr().err


def test_flow_under_a_profile():
    run("example sp-section potential.csv")
    line = "sp-section potential.csv --resistivity 200 --table out.csv"
    assert run(line) == 0
    table = pd.read_csv("out.csv")
    model = wx.SPSection().fit("potential.csv", resistivity=200)
    assert len(table) == len(model.section_)


def test_a_warning_comes_once(capsys):
    run("example bagoue known.csv --part known")
    run("example bagoue new.csv --part new")
    capsys.readouterr()
    columns = "--features power --features sfi"
    line = f"rank known.csv --candidates new.csv {columns}"
    assert run(line) == 0
    assert capsys.readouterr().err.count("watex: warning:") == 1


def test_notes_name_the_options(capsys):
    run("example boundiali sounding.csv --sounding SE4")
    assert run("ves sounding.csv --n-layers 2") == 0
    assert "Try --n-layers 3" in capsys.readouterr().out
    run("example hydraulic-section tests.csv --part tests")
    run("example hydraulic-section line.csv --part line")
    line = "hydraulic-section tests.csv --ert line.csv"
    assert run(f"{line} --view depth --figure out.png") != 0
    assert "--view" in capsys.readouterr().err


def test_map_with_a_forbidden_place(capsys):
    run("example erp-map map.csv")
    place = "--constraints=-100,150=cemetery"
    assert run(f"erp-map map.csv {place} --table axes.csv") == 0
    model = wx.ResistivityMap(constraints={(-100, 150): "cemetery"})
    table = pd.read_csv("axes.csv")
    expected = model.fit("map.csv").points_
    assert len(table) == len(expected)
    assert run("erp-map map.csv --constraints 150") == 2
    assert "not a line and a station" in capsys.readouterr().err


def test_contaminants_against_their_truth(capsys):
    from watex.cli._examples import (
        CONTENTS,
        simulate_contents,
        simulate_river,
    )

    run("example river river.csv")
    run("example contaminants trap.csv")
    line = "contaminants river.csv --contents trap.csv --complete"
    assert run(f"{line} --view series --figure s.png") == 0
    assert run(f"{line} --by month --table m.csv") == 0
    assert "total PCB" in capsys.readouterr().out
    found = pd.read_csv("m.csv").sum(numeric_only=True)
    river, contents = simulate_river(), simulate_contents()
    grams = 86.4 * river["flow"] * river["concentration"] / 1000
    true = [(grams * contents[n]).sum() / 1000 for n in CONTENTS]
    names = "arsenic cadmium chromium copper nickel lead zinc".split()
    ratio = found[[*names, "total PCB"]].to_numpy() / true
    assert ratio == pytest.approx(1, abs=0.06)


def test_budget_of_a_basin(capsys):
    assert run("example basin basin") == 0
    names = ("alpine", "southern", "northern")
    files = " ".join(f"{n}=basin/{n}.csv" for n in names)
    line = f"budget basin/outlet.csv --inputs {files}"
    assert run(f"{line} --by month --table m.csv --name Sea") == 0
    assert "balanced" in capsys.readouterr().out
    assert len(pd.read_csv("m.csv")) == 48
    river = pd.read_csv("basin/alpine.csv")
    river.loc[300:340, "concentration"] = None
    river.to_csv("basin/alpine.csv", index=False)
    assert run(f"{line} --complete --table t.csv") == 0
    assert "alpine.csv: 2.81 % estimated" in capsys.readouterr().out
    table = pd.read_csv("t.csv").set_index("station")
    assert table.loc["alpine", "share"] == pytest.approx(37, abs=3)


def test_own_limits_of_the_sediment(capsys):
    run("example contaminants trap.csv")
    line = "sediment-quality trap.csv"
    assert run(f"{line} --limits lead=20,25 --table q.csv") == 0
    table = pd.read_csv("q.csv").set_index("substance")
    assert table.loc["lead", "status"] == "above the second limit"
    assert {"trend", "trend_low", "trend_high"} <= set(table)
    capsys.readouterr()
    assert run(f"{line} --limits lead=20") == 2
    assert "two numbers" in capsys.readouterr().err


def test_simulated_river_against_its_truth(capsys):
    from watex.cli._examples import simulate_river

    run("example river river.csv")
    true = wx.SedimentFlux().fit(simulate_river()).total_
    assert run("flux river.csv --complete --table a.csv") == 0
    table = pd.read_csv("a.csv")
    assert table["load"].sum() == pytest.approx(true, rel=0.1)
    assert true == pytest.approx(126_000, rel=0.01)


def test_look_of_a_figure(capsys):
    run("example river river.csv")
    line = "flux river.csv --complete --view years --figure y.png"
    look = "--language fr --size 9,5 --frame box --no-numbers"
    assert run(f"{line} {look} --colors matter=navy") == 0
    assert run(f"{line} --colors matter=nothing") == 1
    capsys.readouterr()
    assert run(f"{line} --size 9") == 2
    assert "width and a height" in capsys.readouterr().err
