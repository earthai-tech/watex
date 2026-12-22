"""The ``watex`` command, and the examples of its pages."""

import re
import shlex
import subprocess
import sys
from pathlib import Path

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
    # These two need the section of another method.
    needs_section = {"sp_section", "hydraulic_section"}
    names = {name for name, _ in METHODS.values()} - {""}
    methods = wx.show_plugins("method").query("package == 'watex'")
    assert set(methods.index) - needs_section == names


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


def test_python_m_watex():
    done = subprocess.run(
        [sys.executable, "-m", "watex", "--version"],
        capture_output=True,
        text=True,
        cwd=DOCS.parent.parent,
    )
    assert done.stdout.strip() == f"watex {wx.__version__}"


@pytest.mark.parametrize(
    "page", sorted((DOCS / "cli").glob("*.rst")), ids=lambda p: p.stem
)
def test_examples_of_the_pages(page, capsys):
    blocks = re.findall(
        r"^\.\. code-block:: console\n\n((?:   .*\n|\n)+)",
        page.read_text(encoding="utf8"),
        flags=re.MULTILINE,
    )
    for part in "\n".join(blocks).split("   $ ")[1:]:
        line, _, wanted = part.partition("\n")
        assert line.startswith("watex ")
        code = run(line.removeprefix("watex "))
        assert (code != 0) == ("watex: error:" in wanted), line
        printed = capsys.readouterr()
        found = printed.out + printed.err
        assert_same_words(found.split(), wanted.split(), line)


def assert_same_words(found, wanted, line):
    """Another version of SciPy can change the last digits."""
    assert len(found) == len(wanted), line
    for a, b in zip(found, wanted, strict=True):
        try:
            near = pytest.approx(
                float(b.strip(",")), rel=0.03, abs=0.03
            )
            same = float(a.strip(",")) == near
        except ValueError:
            same = a == b
        assert same or a == b, f"{line}: {a} instead of {b}"


def test_each_command_has_a_page():
    pages = {p.stem for p in (DOCS / "cli").glob("*.rst")}
    names = {n.replace("-", "_") for n in [*METHODS, *OTHERS]}
    assert pages == names | {"index"}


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
