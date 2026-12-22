import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import watex as wx
from watex.exceptions import SurveyError, ValidationError
from watex.utils.chemistry import EQUIVALENT
from watex.water._limits import irrigation_table
from watex.water._plot import _in_diamond, _in_triangle


@pytest.fixture
def lab():
    """Return a balanced fresh water, 4 meq/L of each sign."""
    meq = {
        "calcium": 2.4,
        "magnesium": 1.0,
        "sodium": 0.5,
        "potassium": 0.1,
        "bicarbonate": 3.5,
        "chloride": 0.25,
        "sulfate": 0.15,
        "nitrate": 0.1,
    }
    row = {n: v * EQUIVALENT[n] for n, v in meq.items()}
    return pd.DataFrame([{"site": "F1", **row}])


@pytest.fixture(autouse=True)
def close():
    yield
    plt.close("all")


def test_french_file_with_units_and_detection_limits(tmp_path):
    path = tmp_path / "eau.csv"
    path.write_text(
        "Forage;Ca2+;HCO3-;Chlorures;SO4 2-;As (µg/L);"
        "Conductivité (mS/cm);pH;Remarque\n"
        "F1;40,5;120;12;8;<10;0,38;7,1;clair\n"
        "F2;12;60;nd;5;25;0,2;6,4;\n",
        encoding="utf-8",
    )
    frame = wx.read_water(path)
    assert frame["site"].tolist() == ["F1", "F2"]
    assert frame["calcium"].tolist() == [40.5, 12]
    np.testing.assert_allclose(frame["arsenic"], [0.005, 0.025])
    np.testing.assert_allclose(frame["conductivity"], [380, 200])
    assert np.isnan(frame["chloride"][1])
    assert frame.attrs["below"] == {"arsenic": {0: 0.01}}
    assert "Remarque" in " ".join(frame.attrs["log"])


@pytest.mark.parametrize("unit", ["meq/L", "mmol/L"])
def test_units_give_the_same_water(lab, unit):
    from watex.utils.chemistry import MOLAR

    weights = EQUIVALENT if unit == "meq/L" else MOLAR
    other = lab.copy()
    for name in lab.columns[1:]:
        other[name] = lab[name] / weights[name]
    # Metals stay in mg/L whatever the unit of the ions.
    lab["iron"] = other["iron"] = 0.2
    pd.testing.assert_frame_equal(
        wx.read_water(other, unit=unit), wx.read_water(lab)
    )


def test_alkalinity_gives_the_bicarbonate():
    frame = wx.read_water(
        pd.DataFrame({"Alkalinity (mg/L CaCO3)": [100.08]})
    )
    assert frame["bicarbonate"][0] == pytest.approx(2 * 61.016)


@pytest.mark.parametrize(
    ("table", "match"),
    [
        ({"colour": [1]}, "No substance was found"),
        ({"Ca": ["high"]}, "Row 1 of 'calcium' is not a number"),
        ({"Ca": [-1]}, "negative"),
        ({"Ca (kg)": [1]}, "Unknown unit 'kg'"),
        ({"pH": [15]}, "between 0 and 14"),
    ],
)
def test_bad_files(table, match):
    with pytest.raises(SurveyError, match=match):
        wx.read_water(pd.DataFrame(table))


def test_nitrogen_is_not_read_as_nitrate(lab):
    lab["NO3-N"] = 10.0
    frame = wx.read_water(lab.drop(columns="nitrate"))
    assert "nitrate" not in frame
    assert "NO3-N" in " ".join(frame.attrs["log"])


def test_balanced_fresh_water(lab):
    water = wx.WaterQuality().fit(lab)
    assert water.balance_error_[0] == pytest.approx(0, abs=1e-9)
    assert water.water_type_[0] == "Ca-HCO3"
    # 3.4 meq/L of calcium and magnesium.
    assert water.hardness_[0] == pytest.approx(3.4 * 50.04)
    assert water.sar_[0] == pytest.approx(0.5 / np.sqrt(1.7))
    assert water.status_[0] == "no limit passed"
    assert "E. coli" in water.fit_log_[-1]
    assert "Ca-HCO3" in repr(water.summary())


def test_wrong_balance_is_reported(lab):
    lab["calcium"] *= 2
    water = wx.WaterQuality().fit(lab)
    assert water.balance_error_[0] == pytest.approx(100 * 2.4 / 10.4)
    assert "more than 10%" in " ".join(water.fit_log_)


def test_missing_major_ion_leaves_the_type_unknown(lab):
    water = wx.WaterQuality().fit(lab.drop(columns="sulfate"))
    assert np.isnan(water.balance_error_[0])
    assert np.isnan(water.tds_[0])
    assert water.water_type_[0] == "unknown"
    with pytest.raises(SurveyError, match="Piper"):
        water.plot()


def test_limits_and_status_of_each_sample(lab):
    # The same site twice: each sample keeps its own status.
    lab = pd.concat([lab, lab, lab], ignore_index=True)
    lab["fluoride"] = [0.5, 1.2, 3.0]
    lab["iron"] = [0.1, 2.0, 0.1]
    water = wx.WaterQuality().fit(lab)
    assert water.status_.tolist() == [
        "no limit passed",
        "poor acceptability",
        "above a health limit",
    ]
    first = water.exceedances_.iloc[0]
    assert first["substance"] == "fluoride"
    assert first["ratio"] == pytest.approx(2)
    strict = wx.WaterQuality(limits={"fluoride": 1.0}).fit(lab)
    assert strict.status_[1] == "above a health limit"


def test_nitrate_and_nitrite_act_together(lab):
    lab["nitrate"], lab["nitrite"] = 40.0, 2.0
    passed = wx.WaterQuality().fit(lab).exceedances_
    assert passed["substance"].tolist() == ["nitrate + nitrite"]
    assert passed["ratio"][0] == pytest.approx(0.8 + 2 / 3)


def test_a_coarse_detection_limit_proves_nothing(lab):
    lab["arsenic"] = "<0.05"
    water = wx.WaterQuality().fit(lab)
    assert water.status_[0] == "no limit passed"
    assert "arsenic" not in set(water.ratios_["substance"])
    assert "cannot be compared" in " ".join(water.fit_log_)


@pytest.mark.parametrize(
    ("count", "status"),
    [("<1", "no limit passed"), (4, "above a health limit")],
)
def test_e_coli(lab, count, status):
    lab["E. coli"] = count
    water = wx.WaterQuality().fit(lab)
    assert water.status_[0] == status
    assert "Chemistry alone" not in " ".join(water.fit_log_)


def test_ph_has_a_range(lab):
    lab["pH"] = 5.2
    water = wx.WaterQuality().fit(lab)
    assert water.exceedances_["limit"].tolist() == [6.5]
    assert water.status_[0] == "poor acceptability"


def test_irrigation_follows_the_fao_table():
    table = irrigation_table(
        conductivity=np.array([0.8, 0.5, 0.1, 1.0, 4.0, np.nan]),
        tds=np.array([500, 300, 60, 640, 2600, 1000.0]),
        sar=np.array([1, 1, 1, 10, 25, np.nan]),
        chloride=np.array([1, 5, 11, 1, 1, np.nan]),
        boron=np.full(6, np.nan),
    )
    assert table["salinity"].tolist() == [
        *("moderate", "none", "none"),
        *("moderate", "severe", "moderate"),
    ]
    assert table["infiltration"].tolist() == [
        *("none", "moderate", "severe"),
        *("moderate", "moderate", ""),
    ]
    assert table["sodium"].tolist() == [
        *("none", "none", "none"),
        *("severe", "severe", ""),
    ]
    assert table["chloride"].tolist()[:3] == [
        *("none", "moderate", "severe"),
    ]
    assert set(table["boron"]) == {""}


def test_corners_of_the_piper_diamond():
    # Pure Ca-HCO3 is the left corner, pure Na-Cl the right one.
    left = _in_triangle(np.zeros(2), np.array([0.0, 100.0]))
    right = _in_triangle(np.zeros(2), np.array([0.0, 100.0]))
    right[:, 0] += 124
    places = _in_diamond(left, right)
    middle = 112
    np.testing.assert_allclose(
        places[:, 0], [middle - 50, middle + 50]
    )
    np.testing.assert_allclose(places[0, 1], places[1, 1])


def test_plots(lab):
    water = wx.WaterQuality().fit(lab)
    assert "Piper" in water.plot().get_title(loc="left")
    many = pd.concat([lab] * 9, ignore_index=True)
    many.loc[0, "nitrate"] = 80
    water = wx.WaterQuality().fit(many)
    assert len(water.plot().get_legend().get_texts()) == 2
    title = water.plot("limits").get_title(loc="left")
    assert title == "1 of 9 samples are outside a limit"
    with pytest.raises(ValidationError, match="kind"):
        water.plot("stiff")


@pytest.mark.parametrize("limits", [{"gold": 1.0}, {"fluoride": 0.0}])
def test_bad_limits(lab, limits):
    with pytest.raises(ValidationError):
        wx.WaterQuality(limits=limits).fit(lab)


def test_the_file_is_not_changed(lab):
    before = lab.copy()
    wx.WaterQuality().fit(lab)
    pd.testing.assert_frame_equal(lab, before)


def test_every_limit_has_a_treatment():
    from watex.water._limits import ACCEPTABILITY, HEALTH
    from watex.water._treatment import METHODS, OPTIONS

    limits = {*HEALTH, *ACCEPTABILITY, "e_coli", "nitrate + nitrite"}
    assert set(OPTIONS) == limits
    for options in OPTIONS.values():
        assert options and set(options) <= set(METHODS)


def test_treatment_compares_the_need_with_the_performance(lab):
    lab["fluoride"], lab["arsenic"] = 3.0, 0.025
    plan = wx.WaterQuality().fit(lab).treatment()
    fluoride = plan[plan["substance"].eq("fluoride")]
    assert fluoride["needed"].tolist() == pytest.approx([50] * 4)
    # Arsenic needs 60%: coagulation usually removes only 50%.
    arsenic = plan[plan["substance"].eq("arsenic")].set_index(
        "treatment"
    )
    assert arsenic["enough"]["coagulation and filtration"] == "no"
    assert arsenic["enough"]["activated alumina"] == "yes"
    assert arsenic["also_treats"]["activated alumina"] == "fluoride"
    # A treatment that solves both comes first, "no" comes last.
    assert arsenic.index[0] == "activated alumina"
    assert arsenic["enough"].iloc[-1] == "no"


def test_a_value_out_of_reach_is_never_enough(lab):
    lab["nitrate"] = 80.0
    water = wx.WaterQuality(limits={"nitrate": 10.0}).fit(lab)
    plan = water.treatment().set_index("treatment")
    assert plan["enough"]["anion exchange"] == "no"
    assert plan["enough"]["mixing with a better water"] == "to test"


def test_boiling_is_avoided_when_nitrate_is_high(lab):
    lab["E. coli"] = 20
    plan = wx.WaterQuality().fit(lab).treatment("home")
    assert plan["enough"].tolist() == ["yes"] * 4
    lab["nitrate"] = 90.0
    plan = wx.WaterQuality().fit(lab).treatment("home")
    germs = plan[plan["substance"].eq("e_coli")]
    assert germs["treatment"].iloc[-1] == "boiling"
    assert germs["enough"].iloc[-1] == "avoid"
    assert "concentrates" in germs["caution"].iloc[-1]


def test_scale_and_empty_plan(lab):
    water = wx.WaterQuality().fit(lab)
    assert water.treatment().empty
    assert "enough" in water.treatment()
    lab["nitrate"] = 90.0
    water = wx.WaterQuality().fit(lab)
    sizes = [
        len(water.treatment(s)) for s in ("home", "village", "plant")
    ]
    assert sizes == [1, 3, 4]
    with pytest.raises(ValidationError, match="scale"):
        water.treatment("city")


def test_ph_treatment_follows_the_side(lab):
    lab = pd.concat([lab, lab], ignore_index=True)
    lab["pH"] = [5.5, 9.4]
    plan = wx.WaterQuality().fit(lab).treatment()
    assert plan["treatment"].tolist() == [
        "limestone filter",
        "acid or carbon dioxide",
    ]
