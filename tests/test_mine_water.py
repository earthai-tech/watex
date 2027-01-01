"""Water of a mine: source, trains, shares, irrigation and cost."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import binom

import watex as wx
from watex.exceptions import SurveyError, ValidationError

WET = [5, 6, 7, 10, 11]


@pytest.fixture(scope="module")
def mine():
    return wx.simulate_mine_water()


@pytest.fixture(scope="module")
def source(mine):
    return wx.WaterSource(wet_months=WET).fit(mine.samples)


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def water(**values):
    return pd.DataFrame({n: [v] for n, v in values.items()})


# ---- what the water contains ------------------------------------


def test_design_holds_the_true_high_level():
    """9 times in 10, the value is above the real 95 % level."""
    held = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        table = pd.DataFrame(
            {"arsenic": rng.lognormal(np.log(0.01), 0.6, 12)}
        )
        found = wx.WaterSource().fit(table).table_
        real = 0.01 * np.exp(0.6 * 1.6449)
        held.append(found["design"].iloc[0] >= real)
    assert np.mean(held) >= binom.ppf(0.01, 40, 0.9) / 40


def test_source_says_what_is_not_proved(source):
    table = source.table_.set_index("substance")
    assert table.loc["arsenic", "status"] == "above the limit"
    assert table.loc["sulfate", "status"] == "under the limit"
    assert (table["design"] >= table["highest"])[
        ["arsenic", "iron", "manganese", "lead"]
    ].all()
    assert table.loc["nitrate", "samples_needed"] > 13


def test_source_keeps_the_seasons_apart(mine, source):
    seasons = source.seasons_
    assert "arsenic" in set(seasons["substance"])
    assert source.plot() is not None
    assert source.plot("arsenic") is not None
    with pytest.raises(ValidationError, match="1 to 12"):
        wx.WaterSource(wet_months=[13]).fit(mine.samples)


def test_source_with_values_below_the_detection():
    table = pd.DataFrame(
        {"arsenic": ["<0.001", 0.002, 0.003, "<0.001", 0.004, 0.002]}
    )
    line = wx.WaterSource().fit(table).table_.iloc[0]
    assert line["below"] == 2
    assert 0.004 < line["design"] < 0.04
    never = pd.DataFrame({"lead": ["<0.001"] * 6})
    line = wx.WaterSource().fit(never).table_.iloc[0]
    assert line["status"] == "never detected"


def test_uses_need_all_the_values():
    lab = pd.DataFrame({"site": ["A"], "arsenic": [0.06]})
    table = wx.WaterQuality().fit(lab).uses().set_index("use")
    assert table.loc["drinking", "decision"] == "above a limit"
    # 0.06 mg/L is allowed for crops and cattle, but the rest is not
    # measured.
    for use in ("irrigation", "livestock", "discharge"):
        assert table.loc[use, "decision"] == "unknown"
    own = wx.WaterQuality().fit(lab).uses({"arsenic": 0.05})
    own = own.set_index("use")
    assert own.loc["discharge", "above"] == "arsenic"


def test_cyanide_needs_its_limit():
    lab = pd.DataFrame({"CN (mg/L)": [0.2]})
    quality = wx.WaterQuality().fit(lab)
    assert any("yanide" in note for note in quality.fit_log_)
    quality = wx.WaterQuality(limits={"cyanide": 0.07}).fit(lab)
    assert "cyanide" in quality.uses()["above"].iloc[0]


# ---- treatments ----------------------------------------------------


def test_train_multiplies_the_removals():
    own = {"bed A": {"arsenic": 50}, "bed B": {"arsenic": (80, 80)}}
    train = wx.TreatmentTrain(["bed A", "bed B"], removals=own)
    line = train.fit(water(arsenic=0.1)).table_.iloc[0]
    assert line["treated"] == pytest.approx(0.1 * 0.5 * 0.2)
    assert line["enough"] == "yes"


def test_train_cannot_go_under_what_a_plant_reaches():
    train = wx.TreatmentTrain(["activated alumina"] * 4)
    line = train.fit(water(arsenic=0.02)).table_.iloc[0]
    assert line["treated"] == pytest.approx(0.005)


def test_train_without_a_figure_is_to_test():
    train = wx.TreatmentTrain(["aeration and filtration"])
    line = train.fit(water(iron=3.0)).table_.iloc[0]
    assert line["enough"] == "to test"
    assert np.isnan(line["chance"])
    assert line["treated"] == 3.0


def test_train_does_not_kill_germs_in_a_cloudy_water():
    raw = water(e_coli=500, turbidity=50)
    alone = wx.TreatmentTrain(["chlorination"]).fit(raw)
    row = alone.table_.set_index("substance").loc["e_coli"]
    assert row["treated"] == 500
    assert any("cloudy" in note for note in alone.fit_log_)
    steps = ["coagulation and filtration", "chlorination"]
    good = wx.TreatmentTrain(steps).fit(raw).table_
    assert good.set_index("substance").loc["e_coli", "treated"] < 1


def test_train_warns_about_the_order():
    raw = water(iron=2, arsenic=0.05, e_coli=10)
    steps = ["chlorination", "activated alumina"]
    notes = " ".join(wx.TreatmentTrain(steps).fit(raw).fit_log_)
    assert "not at the end" in notes
    assert "clog" in notes


def test_waste_closes_the_mass():
    own = {"membrane": {"nitrate": 90}}
    train = wx.TreatmentTrain(
        ["membrane"], removals=own, recovery={"membrane": 0.75}
    ).fit(water(nitrate=100))
    lost = train.waste_.iloc[0]
    end = train.table_["treated"].iloc[0]
    assert train.recovery_ == 0.75
    assert 0.75 * end + lost["part"] * lost["nitrate"] == (
        pytest.approx(100)
    )


def test_reverse_osmosis_asks_for_its_recovery():
    train = wx.TreatmentTrain(["reverse osmosis"])
    train.fit(water(arsenic=0.05))
    assert np.isnan(train.recovery_)
    assert any("recovery" in note for note in train.fit_log_)


def test_propose_a_train(source):
    raw = water(arsenic=0.06, e_coli=10)
    found = wx.TreatmentTrain.propose(raw)
    assert found["not_enough"].iloc[0] == ""
    steps = found["steps"].iloc[0].split(" + ")
    assert steps[-1] == "chlorination"
    train = wx.TreatmentTrain(steps).fit(raw)
    assert list(train.status_) == ["enough"]
    hard = wx.TreatmentTrain.propose(source)
    assert "lead" in hard["not_enough"].iloc[0]
    assert "lead" in hard.attrs["log"][0]


def test_train_from_the_values_to_plan_for(source):
    steps = ["coagulation and filtration", "chlorination"]
    train = wx.TreatmentTrain(steps).fit(source)
    raw = train.table_.set_index("substance")["raw"]
    design = source.table_.set_index("substance")["design"]
    assert raw["arsenic"] == pytest.approx(design["arsenic"])
    assert train.plot() is not None


@pytest.mark.parametrize(
    "options",
    [
        {"steps": []},
        {"steps": "chlorination"},
        {"steps": ["magic"]},
        {"steps": ["a"], "removals": {"a": {"arsenic": 120}}},
        {"steps": ["a"], "removals": {"a": {"arsenic": (90, 80)}}},
        {"steps": ["chlorination"], "recovery": {"chlorination": 2}},
    ],
)
def test_train_refuses(options):
    with pytest.raises(ValidationError):
        wx.TreatmentTrain(**options).fit(water(arsenic=0.05))


# ---- batches -------------------------------------------------------

GOOD = {
    "e_coli": 0,
    "turbidity": 0.3,
    "ph": 7.2,
    "chlorine": 0.5,
    "arsenic": 0.002,
}
NEEDED = list(GOOD)


@pytest.mark.parametrize(
    ("change", "decision"),
    [
        ({}, "release"),
        ({"e_coli": "<1"}, "release"),
        ({"e_coli": 1}, "reject"),
        ({"e_coli": "<10"}, "hold"),
        ({"chlorine": 0.1}, "reject"),
        ({"chlorine": None}, "hold"),
        ({"arsenic": 0.009}, "hold"),
        ({"arsenic": 0.011}, "reject"),
        ({"arsenic": "<0.001"}, "release"),
        ({"arsenic": "<0.02"}, "hold"),
        ({"ph": 9.5}, "reject"),
        ({"turbidity": None, "arsenic": 0.5}, "reject"),
    ],
)
def test_decision_of_a_batch(change, decision):
    table = pd.DataFrame([{**GOOD, **change}])
    gate = wx.BatchRelease(NEEDED).fit(table)
    assert gate.table_["decision"].tolist() == [decision]


def test_a_missing_column_holds_every_batch():
    table = pd.DataFrame([GOOD] * 3).drop(columns="e_coli")
    gate = wx.BatchRelease().fit(table)
    assert (gate.released_, gate.held_) == (0, 3)
    assert gate.worst_ == 1.0


def test_no_bad_batch_still_leaves_a_doubt():
    gate = wx.BatchRelease().fit(pd.DataFrame([GOOD] * 90))
    assert gate.in_a_row_ == 90
    assert gate.worst_ == pytest.approx(1 - 0.05 ** (1 / 90))
    assert gate.plot() is not None


def test_batches_of_the_simulated_mine(mine):
    gate = wx.BatchRelease(NEEDED).fit(mine.batches)
    assert gate.released_ + gate.held_ + gate.rejected_ == 365
    assert gate.rejected_ == 6
    with pytest.raises(ValidationError, match="No limit"):
        wx.BatchRelease(["gold"]).fit(mine.batches)
    with pytest.raises(ValidationError, match="range"):
        wx.BatchRelease(ranges={"ph": (9, 6)}).fit(mine.batches)


# ---- shares --------------------------------------------------------


def test_shares_close_the_balance(mine):
    shares = wx.WaterShares(
        {"drinking": 50, "irrigation": 600, "cattle": 200},
        recovery={"drinking": 0.7},
    ).fit(mine.flow)
    table = shares.table_
    parts = table.drop(columns=["date", "flow"]).sum(axis=1)
    np.testing.assert_allclose(parts, table["flow"])
    assert (table.drop(columns="date") >= 0).all(axis=None)
    served = shares.shares_.set_index("use")["served"]
    assert served["drinking"] == 1 > served["cattle"]
    assert shares.plot() is not None


def test_released_water_keeps_what_is_removed():
    shares = wx.WaterShares(
        {"drinking": 50, "irrigation": 100}, recovery={"drinking": 0.5}
    ).fit([700, 300])
    clean = {"drinking": {"arsenic": 0.005}}
    out = shares.quality({"arsenic": 0.06}, clean)
    table = shares.table_
    rest = (table["waste"] + table["released"]).sum()
    mass = out["released"].iloc[0] * rest
    mass += 0.06 * table["irrigation"].sum()
    mass += 0.005 * table["drinking"].sum()
    assert mass == pytest.approx(0.06 * 1000)
    with pytest.raises(ValidationError, match="not one of"):
        shares.quality({"arsenic": 1}, {"fish": {}})


@pytest.mark.parametrize(
    ("uses", "flow"),
    [({}, 1), ({"waste": 1}, 1), ({"a": 0}, 1), ({"a": 1}, [1, -1])],
)
def test_shares_refuse(uses, flow):
    with pytest.raises(ValidationError):
        wx.WaterShares(uses).fit(flow)


# ---- irrigation ----------------------------------------------------


def test_irrigation_lowers_the_limits():
    raw = water(arsenic=0.06, conductivity=560)
    plan = wx.IrrigationPlan(100, area=2, soil_limits={"arsenic": 20})
    plan.fit(raw)
    assert plan.depth_ == pytest.approx(1825)
    line = plan.table_.iloc[0]
    assert line["adjusted"] == pytest.approx(0.1 * 1000 / 1825)
    assert plan.status_ == "above a limit"
    # 0.06 g in each m3, 18250 m3 on 1 ha, in 2600 t of soil.
    assert line["gain"] == pytest.approx(0.06 * 18250 / 2600)
    assert line["years"] == pytest.approx(20 / line["gain"])
    dry = wx.IrrigationPlan(100, area=2, days=150).fit(raw)
    assert dry.status_ == "within the limits"
    assert dry.table_["adjusted"].iloc[0] == 0.1
    assert plan.plot() is not None


def test_leaching_and_area():
    raw = water(conductivity=1700)
    plan = wx.IrrigationPlan(
        100, need=5, efficiency=0.8, crop="maize"
    ).fit(raw)
    assert plan.leaching_ == pytest.approx(1.7 / (5 * 1.7 - 1.7))
    gross = 5 / 0.8 / (1 - 0.25)
    assert plan.area_ == pytest.approx(100 / gross / 10)
    salty = wx.IrrigationPlan(100, crop="bean")
    assert salty.fit(water(conductivity=3000)).status_ == "too salty"
    with pytest.raises(ValidationError):
        wx.IrrigationPlan(100, crop="moss").fit(raw)


# ---- cost ----------------------------------------------------------


def lines(price=475, **changes):
    table = pd.DataFrame(
        [
            ("water", "income", "m3", price, 1),
            ("bottles", "income", "m3", 500, 50 / 700),
            ("field", "income", "m3", 100, 100 / 700),
            ("chemicals", "cost", "m3", 200, 1),
            ("bottling", "cost", "m3", 350, 50 / 700),
            ("fixed", "cost", "year", 58e6, 1),
        ],
        columns=["name", "kind", "basis", "amount", "share"],
    )
    return table.assign(**changes)


def test_cost_against_a_calculation_by_hand():
    cost = wx.ServiceCost(700).fit(lines())
    assert cost.result_ == pytest.approx(18.65e6)
    assert cost.break_even_ == pytest.approx(529.7, abs=0.05)
    assert np.isnan(cost.loss_chance_)
    lower = wx.ServiceCost(700).fit(lines(450))
    assert lower.break_even_ == pytest.approx(577.8, abs=0.05)
    less = wx.ServiceCost(700, load=0.75).fit(lines())
    assert less.result_ == pytest.approx(-0.51e6, abs=0.01e6)
    # At the flow that covers the costs, nothing is won or lost.
    same = wx.ServiceCost(700, load=cost.break_even_ / 700)
    assert same.fit(lines()).result_ == pytest.approx(0, abs=1)


def test_loan_is_paid():
    table = pd.DataFrame(
        {
            "name": ["plant"],
            "kind": ["investment"],
            "amount": [1000.0],
            "life": [10],
        }
    )
    plain = wx.ServiceCost(1).fit(table)
    assert plain.result_ == pytest.approx(-100)
    yearly = -wx.ServiceCost(1, rate=0.08).fit(table).result_
    worth = sum(yearly / 1.08**y for y in range(1, 11))
    assert worth == pytest.approx(1000)
    assert plain.break_even_ == np.inf


def test_ranges_give_a_chance_of_loss():
    table = lines()
    low, high = table["amount"] * 0.8, table["amount"] * 1.3
    cost = wx.ServiceCost(700, load=(0.5, 0.8, 1))
    cost.fit(table.assign(low=low, high=high))
    assert 0.2 < cost.loss_chance_ < 0.95
    assert cost.low_ < cost.high_
    assert cost.effects_["name"].iloc[0] in ("water", "fixed")
    price = cost.price("water", chance=0.1)
    fixed = table.assign(low=low, high=high)
    fixed.loc[0, ["amount", "low", "high"]] = price
    again = wx.ServiceCost(700, load=(0.5, 0.8, 1)).fit(fixed)
    assert again.loss_chance_ == pytest.approx(0.1, abs=0.02)
    assert cost.plot() is not None
    assert cost.plot_effects() is not None


@pytest.mark.parametrize(
    ("table", "message"),
    [
        (lines().drop(columns="kind"), "no column kind"),
        (lines(kind="gift"), "can be income"),
        (lines(basis="week"), "can be m3"),
        (lines(share=2), "share"),
        (lines(low=1000, high=2000), "in this order"),
        (lines(kind="investment"), "life"),
    ],
)
def test_cost_refuses(table, message):
    with pytest.raises(SurveyError, match=message):
        wx.ServiceCost(700).fit(table)


# ---- pit -----------------------------------------------------------


@pytest.mark.parametrize("k", [1e-7, 1e-6, 5e-6])
def test_walls_against_a_numerical_solution(k):
    """Integrate the flow to the pit, without the formula."""
    rate = 0.1 / (365.25 * 86400)
    radius, depth = 150.0, 50.0

    def level_at_the_pit(reach):
        # u = h2 and its flux r du/dr, from the reach to the pit.
        found = solve_ivp(
            lambda r, y: [y[1] / r, -2 * rate / k * r],
            (reach, radius),
            [depth**2, 0.0],
            rtol=1e-9,
        )
        return found.y[0, -1]

    reach = brentq(level_at_the_pit, radius * 1.01, 1e4)
    pit = wx.PitInflow(radius, depth, k, 100, floor_conductivity=0)
    pit.fit()
    assert pit.reach_ == pytest.approx(reach, rel=1e-4)
    flow = rate * np.pi * (reach**2 - radius**2) * 86400
    assert pit.flow_ == pytest.approx(flow, rel=1e-3)
    far = wx.PitInflow(radius, depth, k, 100).fit()
    assert far.drawdown(radius) == pytest.approx(depth)
    assert far.drawdown(5000) == pytest.approx(0, abs=1e-3)


def test_pit_floor_rain_and_range():
    pit = wx.PitInflow(
        150, 50, (3e-7, 3e-6), 100, rain=1200, anisotropy=4
    ).fit()
    assert pit.low_ < pit.flow_ < pit.high_
    k = np.sqrt(3e-7 * 3e-6)
    floor = 4 * 150 * k / 2 * 50 * 86400
    assert pit.floor_ == pytest.approx(floor)
    assert pit.rain_ == pytest.approx(1.2 * np.pi * 150**2 / 365.25)
    assert pit.plot() is not None


def test_pit_finds_its_conductivity():
    real = wx.PitInflow(150, 50, 8e-7, 100).fit()
    guess = wx.PitInflow(150, 50, 1e-7, 100).fit(real.flow_)
    assert guess.conductivity_ == pytest.approx(8e-7, rel=1e-6)
    assert guess.flow_ == pytest.approx(real.flow_)
    assert any("far from" in note for note in guess.fit_log_)


@pytest.mark.parametrize(
    "options",
    [
        {"conductivity": (1e-6, 1e-7)},
        {"conductivity": (1e-7, 1e-6, 1e-5)},
        {"water_in_pit": 50},
        {"recharge": 0},
    ],
)
def test_pit_refuses(options):
    settings = {
        "radius": 150,
        "depth": 50,
        "conductivity": 1e-6,
        "recharge": 100,
    }
    with pytest.raises(ValidationError):
        wx.PitInflow(**{**settings, **options}).fit()
    with pytest.raises(ValidationError, match="more than the rain"):
        wx.PitInflow(**settings).fit(-5)


@pytest.mark.parametrize(
    "size, factor", [(4, 3.957), (10, 2.568), (20, 2.208), (50, 1.965)]
)
def test_source_has_the_factors_of_the_tables(size, factor):
    """One-sided factors for 95 % of the days, confidence 90 %."""
    found = wx.WaterSource()._factor(size)
    assert found == pytest.approx(factor, abs=1e-3)
