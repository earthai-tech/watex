# WATex 2.0: water exploration in Python

Geophysics, machine learning and hydrogeology, from field data to decisions, with their uncertainty. Every method follows one pattern: create, `fit`, read the results.

**Status: in development.** The file readers, the field datasets, resistivity profiling (ERP), vertical sounding (VES), pumping tests, prediction models, the ranking of new sites and the simulation of electrical sections work.

## Read field data

```python
import watex as wx

profile = wx.read_erp("line1.csv")  # or an Excel file
sounding = wx.read_ves("soundings.xlsx", sounding="SE1")
example = wx.datasets.load_gbalo(line=1)
```

Common column names are recognized. `profile.attrs["log"]` lists what WATex decided.

## Find where to drill on a profile

```python
erp = wx.ResistivityProfiling(constraints={360: "waste site"})
erp.fit("line1.csv")
print(erp.summary())
erp.plot()
```

## Find the layers under a point

```python
ves = wx.VerticalSounding(n_layers=3)
ves.fit("soundings.xlsx", sounding="SE1")
ves.resistivity_, ves.thickness_
print(ves.summary())  # with 95 percent intervals
ves.plot()
```

## Measure the performance of a borehole

```python
wx.specific_capacity(5, static_level=10, dynamic_level=[12, 20, 35])

test = wx.PumpingTest()  # minutes and m3/h by default
test.fit("test.csv", pumping_rate=6)
print(test.summary())
test.long_term_yield(available_drawdown=8, years=10)

steps = wx.StepDrawdownTest().fit("steps.csv")
steps.efficiency(4)
```

`PumpingTest(method=...)` accepts `"theis"`, `"cooper_jacob"` and `"recovery"`.

## Read or simulate an electrical section

```python
survey = wx.read_ert("L22.dat", topography="elevation.csv")
survey.plot()  # or survey.plot("phase")

plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
mesh = wx.Mesh2D.from_survey(plan)
rho = mesh.fill(800)
rho[mesh.box(x=(140, 160), depth=(2, 50))] = 60  # a fracture zone
wx.Ground2D(mesh, rho).simulate(plan, noise=0.03).plot()
```

Simulate before you go to the field: it shows if a survey can see your target.

## Find the resistivity section (ERT)

```python
ert = wx.ERT().fit("line1.dat")  # Res2dinv file, .WDA file or table
print(ert.summary())
ert.plot()  # the section
ert.plot("all")  # measured, calculated and section
ert.plot("measured")  # or "calculated", alone
ert.plot(["measured", "section"])  # the views you want
ert.plot("misfit")  # find the bad measurements
ert.section_.to_csv("line1_section.csv")
```

Add `topography="elevation.csv"` for hills, and `style="blocky"` for sharp limits.

Hills show the distances on the ground surface. Write names there instead with `ert.plot(stations=True)` for S1, S2 and so on, or `ert.plot(stations={"BH1": 120, "BH2": 240})`.

## Separate clay from salt water (IP)

```python
ip = wx.IP().fit("line1.dat")  # with chargeability or phase
ip.plot("all")
ip.plot(["section", "ip"])  # resistivity over chargeability
ip.plot("normalized")
```

Clay and salt water both have a low resistivity, but only clay is clearly polarized.

## Follow the polarization with the frequency (SIP)

```python
sip = wx.SIP().fit("L22_F*.dat")  # one file for each frequency
sip.plot(["section", "phase"])  # or one view, or "all"
sip.plot("phase", frequency=1.0)
sip.plot("relaxation_time")  # only where the data give it
sip.plot_spectrum(x=55, depth=8)
```

A relaxation time needs a wide band, usually more than two decades of frequency. Plan it first with `wx.SpectralGround2D`.

## Start from the raw signals (SSIP)

```python
ssip = wx.SSIP().fit("L22/*.SRS", topography="elevation.csv")
ssip.processor_.table_  # resistance and phase, with their errors
ssip.plot_signal(a=540, m=860)  # the ground and the cables
ssip.plot(["section", "phase"])
```

WATex removes the coupling between the cables, and takes the errors from the repeats of the signal.

## Follow the water with natural voltages (SP)

```python
sp = wx.SelfPotential().fit("sp.csv")  # simple sources
sp.sources_  # position, depth, shape

flow = wx.SPSection().fit("sp.csv", resistivity=ert)  # a fitted ERT
flow.zones_  # where the water leaves and arrives
flow.plot()
```

Several shapes often explain the same profile, so `sp.alternatives_` gives the depth for each one.

## Check the water

```python
water = wx.WaterQuality().fit("analyses.xlsx")  # one row per sample
print(water.summary())  # balance, water type, hardness, status
water.exceedances_  # each limit passed, the worst first
water.irrigation_  # salinity, sodium, chloride, boron

water.treatment()  # what can bring each sample under its limits
water.treatment("home")  # only what a family can use

water.plot()  # Piper diagram
water.plot("limits")  # each value against its limit
```

Names such as `Ca`, `HCO3` or `Chlorures`, units in a column name such as `As (µg/L)`, and values such as `<0.01` are understood. The limits are those of the World Health Organization (2026). Use `limits={"fluoride": 1.0}` for your national ones.

## Rank new sites

```python
study = wx.GroundwaterExploration(minimum_flow=1.0)
study.fit("surveys.csv", "boreholes.csv")  # joined by site name
print(study.summary())  # quality in areas the model did not see

sites = study.predict("candidates.csv")  # the best site first
study.plot(sites)
```

Each site has its chance to pass the minimum flow, and its expected flow with a 90 percent interval. Instead of a table, you can give the files of each site: `{"S1": {"erp": "s1_erp.csv", "ves": "s1_ves.csv"}}`.

`watex.uncertainty` gives the same intervals to any other model.

## Chain the steps, from field files to a model

`SurveyPipeline` prepares one survey, then applies a method. The last step is the method.

```python
def cut_peaks(profile):
    profile["resistivity"] = profile["resistivity"].clip(upper=5000)
    return profile


line = wx.SurveyPipeline([cut_peaks, "erp"]).fit("line1.csv")
print(line.summary())  # also says what each step did
line.plot()
```

`SurveyFeatures` measures all your sites and gives one table. It is the first step of a scikit-learn pipeline.

```python
from sklearn.pipeline import make_pipeline

sites = {
    "S1": {"erp": "s1_erp.csv", "ves": "s1_ves.csv"},
    "S2": {"erp": "s2_erp.csv", "ves": "s2_ves.csv"},
}  # and so on, or a DataFrame with the columns erp and ves

model = make_pipeline(wx.SurveyFeatures(), wx.GroundwaterRegressor())
model.fit(sites, flow)
model.predict(new_sites)
```

Choose the options of each method with `wx.SurveyFeatures({"erp": "erp", "ves": wx.VerticalSounding(n_layers=4)})`.

## Add your own method or step

`wx.show_plugins()` lists the names that you can use. Add yours for one session:

```python
wx.register_plugin("cut_peaks", cut_peaks)
wx.SurveyPipeline(["cut_peaks", "erp"])
```

A package adds its own without any change in WATex. In its `pyproject.toml`:

```toml
[project.entry-points."watex.methods"]
refraction = "my_package:Refraction"

[project.entry-points."watex.steps"]
cut_peaks = "my_package:cut_peaks"
```

A step is a function, or a class with `transform`. A method is a class like this one:

```python
from watex.base import BaseSurveyModel


class Refraction(BaseSurveyModel):
    """Velocity of the ground."""

    _kind = "Seismic refraction"  # title of the summary
    _results = {"velocity": "m/s"}  # results and their units

    def __init__(self, *, spacing=5.0):
        self.spacing = spacing

    def fit(self, data):
        self.velocity_ = float((self.spacing / data["time"]).mean())
        return self._finish([])  # what you decided for the user
```

`wx.check_plugin("refraction", data)` tests that it follows the rules.

## Predict at new sites

```python
X, flow = wx.datasets.load_bagoue(return_X_y=True)
X, flow = X[flow > 0], flow[flow > 0]

model = wx.GroundwaterClassifier()  # or GroundwaterRegressor
model.fit(X, wx.flow_classes(flow))
model.predict(X_new)

wx.validate_spatially(
    model,
    X,
    wx.flow_classes(flow),
    places=X[["easting", "northing"]],
    block_size=10_000,
)
```

The last table compares the model with a simple guess, at random sites and in new areas.

## Predict permeability from logs

K is measured in a few layers only. `MXS`, the mixture learning strategy, also learns from the other layers.

```python
X, k = wx.datasets.load_hongliu(return_X_y=True)
y = wx.permeability_classes(k)  # K1, K2, K3, or None if unknown

model = wx.MXS(n_groups=3).fit(X, y)
model.predict(X_new)  # a class of K for each layer
model.predict_risk(X_new)  # risk that the class is wrong

wx.validate_boreholes(model, X, y, boreholes=X["borehole"])
```

Trust the score in new boreholes, not the one on random layers.

## Study rocks and polarization spectra

```python
from watex.petrophysics import ArchieModel, ColeCole

rock = ArchieModel().fit(porosity, resistivity, water_resistivity)
rock.porosity(resistivity=250, water_resistivity=10)

spectrum = ColeCole().fit(frequency, amplitude, phase)
spectrum.chargeability_, spectrum.relaxation_time_
spectrum.plot()
```

`watex.petrophysics` also has `WaxmanSmitsModel`, `SurfaceConductivityModel`, `DoubleColeCole`, `HavriliakNegami`, `MaximumPhaseAngle`, `DebyeDecomposition`, `StretchedExponential` and `SIPPermeabilityRegressor`.

## Work on the code

```
pip install -e ".[dev]"
pytest
ruff check .
```

## Read the documentation

It has a chapter for each method, the theory and the full API.

```
pip install -e ".[docs]"
sphinx-build docs/source docs/_build/html
```

Then open `docs/_build/html/index.html`. To write a page, follow the [guidelines](docs/GUIDELINES.md).
