"""The base of the data processing: edit, undo, recipe, figure."""

import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import NotFittedError, ValidationError
from watex.processing._work import GROUPS, KINDS, STEPS, Work
from watex.survey import Shot, SpreadSpectrumSurvey


@pytest.fixture(scope="module")
def plan():
    return wx.make_survey("dipole_dipole", n_electrodes=16)


@pytest.fixture(scope="module")
def mesh(plan):
    return wx.Mesh2D.from_survey(plan)


@pytest.fixture(scope="module")
def line(plan, mesh):
    ground = wx.Ground2D(mesh, 100.0)
    return ground.simulate(plan, random_state=0)


@pytest.fixture(scope="module")
def spectral(plan, mesh):
    ground = wx.SpectralGround2D(mesh, 100.0, 0.1, 1.0, 0.5)
    return ground.simulate(plan, [0.1, 1, 10], random_state=0)


@pytest.fixture
def sounding():
    return pd.DataFrame(
        {
            "ab2": [1.0, 2, 3, 3, 5, 8],
            "mn2": [0.4] * 6,
            "resistivity": [90.0, 80, 70, 72, 60, 6000],
        }
    )


def test_a_sounding_goes_to_the_inversion(sounding):
    work = wx.DataProcessor().fit(sounding)
    work.apply("repeats").apply("limits", high=1000)
    data = work.data_
    assert list(data["ab2"]) == [1, 2, 3, 5]
    assert data["resistivity"][2] == pytest.approx(np.sqrt(70 * 72))
    assert "use" not in data
    model = wx.VerticalSounding(n_layers=2).fit(data)
    assert len(model.resistivity_) == 2
    # The data of the person did not change.
    assert sounding["resistivity"].iloc[-1] == 6000


def test_kinds_are_found(line, spectral, sounding):
    profile = {"station": [0, 10, 20], "resistivity": [5, 6, 7]}
    for data, kind in (
        (sounding, "sounding"),
        (pd.DataFrame(profile), "profile"),
        (line, "line"),
        (line.to_frame(), "line"),
        (spectral, "spectral"),
    ):
        work = wx.DataProcessor().fit(data)
        assert work.preview("limits", low=-1e9).kind == kind
    with pytest.raises(ValidationError, match="Leave `kind` out"):
        wx.DataProcessor(kind="profile").fit(line)


def test_undo_redo_reset(sounding):
    work = wx.DataProcessor().fit(sounding)
    with pytest.raises(ValidationError, match="no step to undo"):
        work.undo()
    work.apply("repeats").apply("limits", high=1000)
    after = work.table_
    work.undo()
    assert work.n_data_ == 5 and len(work.history_) == 1
    work.redo()
    pd.testing.assert_frame_equal(work.table_, after)
    with pytest.raises(ValidationError, match="no step to do again"):
        work.redo()
    work.reset()
    assert work.n_data_ == 6 and work.history_.empty
    # A new step after `undo` starts another way.
    work.apply("limits", high=1000)
    with pytest.raises(ValidationError, match="no step to do again"):
        work.redo()


def test_a_wrong_step_changes_nothing(sounding):
    work = wx.DataProcessor().fit(sounding)
    for name, options, message in (
        ("limit", {}, "limits"),
        ("geometry", {}, "does not work on this data"),
        ("limits", {"hihg": 3}, "high"),
        ("limits", {"high": "3"}, "without quotes"),
        ("limits", {}, "at least one"),
        ("reject", {"rows": [99]}, "from 0 to 5"),
        ("write", {"rows": 0, "value": -5}, "more than 0"),
        ("write", {"rows": 0, "column": "phase"}, "one of"),
    ):
        with pytest.raises(ValidationError, match=message):
            work.apply(name, **options)
    assert work.history_.empty and work.n_data_ == 6


def test_edits_by_hand_are_not_in_the_recipe(sounding):
    work = wx.DataProcessor().fit(sounding)
    work.apply("write", rows=5, column="resistivity", value=55)
    work.apply("reject", rows=[0, 1]).apply("restore", rows=1)
    work.apply("repeats")
    assert work.n_rejected_ == 1
    history = work.history_
    assert list(history["changed"]) == [1, 0, 0, 1]
    assert list(history["rejected"]) == [0, 2, -1, 1]
    assert work.recipe() == [("repeats", {})]
    every = work.recipe(by_hand=True)
    same = wx.DataProcessor(every).fit(sounding)
    pd.testing.assert_frame_equal(same.table_, work.table_)
    again = wx.DataProcessor(work.recipe()).fit(sounding)
    assert again.n_data_ == 5


def test_resistance_and_resistivity_agree(line):
    work = wx.DataProcessor().fit(line)
    factor = line.geometric_factor
    work.apply("write", rows=3, value=500.0)
    row = work.table_.iloc[3]
    assert row["resistance"] == pytest.approx(500 / factor[3])
    work.apply("write", rows=3, column="resistance", value=2.0)
    row = work.table_.iloc[3]
    assert row["resistivity"] == pytest.approx(2 * factor[3])
    work.apply("geometry", most=1000)
    data = work.data_
    assert abs(data.geometric_factor).max() <= 1000
    assert len(data) == work.n_data_ < len(line)


def test_topography_stays(line):
    places = pd.DataFrame({"x": [0, 75], "elevation": [10, 20]})
    hill = wx.read_ert(line.to_frame(), topography=places)
    work = wx.DataProcessor().fit(hill).apply("reject", rows=0)
    pd.testing.assert_frame_equal(
        work.data_.topography, hill.topography
    )


def test_all_the_frequencies_follow(spectral):
    work = wx.DataProcessor().fit(spectral)
    work.apply("geometry", most=1000).apply("frequencies", high=5)
    data = work.data_
    assert list(data.frequency) == [0.1, 1]
    assert data.phase.shape == (work.n_data_, 2)
    use = work.table_["use"].to_numpy()
    np.testing.assert_allclose(data.phase, spectral.phase[use][:, :2])
    with pytest.raises(ValidationError, match="two frequencies"):
        work.apply("frequencies", high=0.1)


def test_recordings_keep_their_signals():
    """A channel that is rejected leaves its shot."""
    frequency = np.arange(1, 17) / 8.0
    turn = np.exp(1j * np.linspace(0, 6, 20 * 16)).reshape(20, 16)
    shots = []
    for a in (0.0, 10.0):
        m = a + np.array([20.0, 30, 40])
        ratio = np.array([0.5, 0.2, 0.1]) * np.exp(-0.01j)
        shots.append(
            Shot(
                name=f"shot{a:g}",
                a=a,
                b=np.inf,
                m=m,
                n=m + 10,
                frequency=frequency,
                current=2 * turn,
                voltage=ratio[:, None, None] * 2 * turn,
            )
        )
    survey = SpreadSpectrumSurvey(shots)
    work = wx.DataProcessor().fit(survey)
    assert work.n_data_ == 6
    row = work.table_.query("a == 10 and m == 40").index
    work.apply("reject", rows=row)
    data = work.data_
    assert [len(shot.m) for shot in data.shots] == [3, 2]
    assert list(data.shots[1].m) == [30, 50]
    np.testing.assert_allclose(
        data.shots[1].voltage, shots[1].voltage[[0, 2]]
    )
    # New signals give a new table, and the row stays rejected.
    after = work.work_
    before = after.copy()
    after.recordings = SpreadSpectrumSurvey(shots)
    after.settle(before)
    assert after.use.sum() == 5
    work.reset()
    assert [len(shot.m) for shot in work.data_.shots] == [3, 3]


def test_figures(line, sounding):
    work = wx.DataProcessor(["repeats"]).fit(sounding)
    (ax,) = work.apply("reject", rows=0).plot()
    names = [text.get_text() for text in ax.get_legend().texts]
    assert names == ["Before", "After", "Rejected"]
    axes = wx.DataProcessor(["geometry"]).fit(line).plot()
    assert len(axes) == 2
    with pytest.raises(ValidationError, match="phase"):
        work.plot("phase")


def test_rejected_values_are_drawn_as_measured():
    table = pd.DataFrame(
        {"station": [0, 10, 20], "resistivity": [90.0, 900.0, 80.0]}
    )
    steps = [("limits", {"high": 500}), ("factor", {"factor": 2})]
    ax = wx.DataProcessor(steps).fit(table).plot()[0]
    cross = next(
        line for line in ax.lines if line.get_label() == "Rejected"
    )
    np.testing.assert_allclose(cross.get_ydata(), [900])


def test_figure_of_one_frequency(spectral, line):
    work = wx.DataProcessor().fit(spectral)
    one = work.work_.at_frequency(9.0)
    assert one.frequency == 10
    phase = one.table["phase"].to_numpy()
    np.testing.assert_allclose(phase, spectral.phase[:, 2])
    work.apply("frequencies", high=5)
    assert len(work.plot("phase", frequency=9.0)) == 2
    with pytest.raises(ValidationError, match="several frequencies"):
        wx.DataProcessor().fit(line).plot(frequency=1.0)


def test_available_and_not_fitted(line):
    steps = wx.DataProcessor().fit(line).available()
    assert "geometry" in steps.index
    assert "repeats" not in steps.index
    assert not {"reject", "restore", "write"} & set(steps.index)
    with pytest.raises(NotFittedError):
        wx.DataProcessor().apply("limits")
    with pytest.raises(ValidationError, match="pairs"):
        wx.DataProcessor([3]).fit(line)


@pytest.mark.parametrize("name", list(STEPS))
def test_every_step_is_described(name):
    """A window shows these texts: they must exist and be short."""
    one = STEPS[name]
    assert one.group in GROUPS and set(one.kinds) <= set(KINDS)
    assert one.tip.endswith(".") and len(one.title) < 40
    names = [option.name for option in one.options]
    assert len(set(names)) == len(names)
    for option in one.options:
        assert option.title
        if option.type == "choice":
            assert option.default in option.choices
        if option.default is None:
            assert option.empty, "say what an empty box means"
    if not one.hidden:
        one.check({})


def test_a_profile_measured_twice():
    twice = pd.DataFrame(
        {"station": [0, 10, 10, 20], "resistivity": [50, 40, 90, 60]}
    )
    work = wx.DataProcessor(["repeats"]).fit(twice)
    assert work.data_["resistivity"][1] == pytest.approx(60)
    assert wx.read_erp(work.data_)["station"].tolist() == [0, 10, 20]


def test_the_words_of_the_instrument_stay(line):
    """The current and the contact tell the quality of the data."""
    count = len(line)
    field = line.to_frame().assign(
        current=100.0,
        contact=np.arange(count) + 1.0,
        date=pd.Timestamp("2026-12-24"),
        stack="wrong",
    )
    hill = pd.DataFrame({"x": [0, 75], "elevation": [10, 20]})
    work = wx.DataProcessor().fit(wx.read_ert(field, topography=hill))
    work.apply("write", rows=2, value=90).apply("geometry", most=1000)
    table = work.table_
    assert table["contact"].tolist() == field["contact"].tolist()
    assert work.data_.data["date"].notna().all()
    assert "stack" not in table
    profile = wx.read_erp(
        pd.DataFrame(
            {
                "station": [10, 0, 20],
                "resistivity": [5, 6, 7],
                "deviation": [1, 2, 3],
            }
        )
    )
    found = wx.DataProcessor().fit(profile).table_
    assert found["deviation"].tolist() == [2, 1, 3]


def test_delete_and_same_values(sounding):
    work = wx.DataProcessor().fit(sounding)
    start = work.work_
    work.apply("reject", rows=0)
    assert work.work_.same_values(start)
    work.apply("delete", rows=[0, 1])
    assert list(work.table_["ab2"]) == [3, 3, 5, 8]
    assert not work.work_.same_values(start)
    assert work.preview("limits", high=100).note.startswith("1 ")
    assert not work.can_redo and work.undo().can_redo


def test_a_copy_can_change_alone(sounding):
    work = Work("sounding", sounding.assign(use=True))
    other = work.copy()
    assert other.reject([0]) == 1
    assert work.use.all()
