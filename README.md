<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/readme/banner-dark.webp"/>
    <img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/readme/banner-light.webp" alt="WATex: water exploration in Python" width="100%"/>
  </picture>
  <br/>
  <a href="https://github.com/earthai-tech/watex/actions/workflows/tests.yml?query=branch%3Av2"><img alt="Tests" src="https://github.com/earthai-tech/watex/actions/workflows/tests.yml/badge.svg?branch=v2"/></a>
  <a href="https://codecov.io/gh/earthai-tech/watex/tree/v2"><img alt="Coverage" src="https://codecov.io/gh/earthai-tech/watex/branch/v2/graph/badge.svg"/></a>
  <img alt="Version 2.0 in development" src="https://img.shields.io/badge/v2.0-in%20development-orange"/>
  <a href="https://github.com/earthai-tech/watex/blob/v2/LICENSE"><img alt="License BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-blue"/></a>
  <a href="https://doi.org/10.1016/j.softx.2023.101367"><img alt="Paper in SoftwareX" src="https://img.shields.io/badge/paper-SoftwareX%202023-0b7285"/></a>
  <br/>
  <img alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white"/>
  <img alt="Linux, macOS and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey"/>
  <a href="https://scikit-learn.org"><img alt="Works like scikit-learn" src="https://img.shields.io/badge/API-scikit--learn%20style-F7931E?logo=scikitlearn&logoColor=white"/></a>
  <a href="https://github.com/astral-sh/ruff"><img alt="Code style: ruff" src="https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black"/></a>
  <br/>
  <a href="https://github.com/earthai-tech/watex/commits/v2"><img alt="Last commit" src="https://img.shields.io/github/last-commit/earthai-tech/watex/v2"/></a>
  <a href="https://doi.org/10.5281/zenodo.7744732"><img alt="Zenodo DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7744732-blue"/></a>
  <a href="https://github.com/earthai-tech/watex/issues"><img alt="Issues" src="https://img.shields.io/github/issues/earthai-tech/watex"/></a>
  <a href="https://github.com/earthai-tech/watex/pulls"><img alt="Pull requests welcome" src="https://img.shields.io/badge/PRs-welcome-brightgreen"/></a>
  <a href="https://github.com/earthai-tech/watex/stargazers"><img alt="Stars" src="https://img.shields.io/github/stars/earthai-tech/watex?style=flat&color=yellow"/></a>
</div>

---

**WATex** is a Python toolkit for groundwater. It images the ground from electrical surveys, predicts what a site can give, and follows the water from the pumping test to the village. Every method works like scikit-learn: create it, `fit` it, read the results. The answers come with their uncertainty.

<div align="center">

[**Quick start**](https://github.com/earthai-tech/watex/blob/v2/docs/source/getting_started/quickstart.rst) ·
[User guide](https://github.com/earthai-tech/watex/tree/v2/docs/source/user_guide) ·
[Examples](https://github.com/earthai-tech/watex/tree/v2/docs/source/examples) ·
[Theory](https://github.com/earthai-tech/watex/tree/v2/docs/source/theory) ·
[Changelog](https://github.com/earthai-tech/watex/blob/v2/docs/source/release_notes/changelog.rst)

</div>

> [!NOTE]
> Version 2.0 is a complete rewrite, still in development. Its functions can change before the release. The published version is 0.3: see [Coming from version 0.3](#coming-from-03).

## ✨ Highlights

- ⚡ **Electrical imaging**: profiles (ERP), soundings (VES) and 2D sections (ERT) with topography, from Res2dinv files, Excel or CSV.
- 🧲 **Polarization**: IP to separate clay from water, SIP over several frequencies, SSIP from the raw signals of the instrument, and natural voltages (SP).
- 🧠 **Machine learning**: flow classes, expected flow and permeability, scored in areas that the model never saw.
- 🎯 **Uncertainty**: intervals for layers, sections, flows and yields, and the chance that a site gives enough water.
- 💧 **Hydrogeology**: specific capacity, pumping and step tests, long-term yield, water quality against the WHO limits, and possible treatments.
- 🏘️ **Water supply**: villages that will lack water, and which ones to help first.
- 🧪 **Planning**: simulate a survey before going to the field, to see whether it can find your target.
- 🔗 **Pipelines and plug-ins**: chain the steps from field files to a model, and add your own methods.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/earthai-tech/watex/blob/v2/docs/source/examples/water_or_clay.rst"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/examples/hill_water_or_clay.png" alt="Resistivity and chargeability sections under a hill"/></a>
      <p align="center"><b>Water or clay?</b> Two zones conduct the current. Only the right one is polarized: it is clay.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/earthai-tech/watex/blob/v2/docs/source/examples/map_of_sites.rst"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/examples/bagoue_map.png" alt="Map of fifty sites and intervals of the ten best ones"/></a>
      <p align="center"><b>Where first?</b> Fifty sites of Bagoue ranked by their expected flow. The crosses are the measured flows.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/pumping.rst"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/user_guide/pumping_and_step_tests.png" alt="A pumping test and a step test with their models"/></a>
      <p align="center"><b>How much, and for how long?</b> A pumping test for the aquifer, a step test for the borehole.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/water_quality.rst"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/user_guide/water_piper_and_limits.png" alt="Piper diagram and each value against its limit"/></a>
      <p align="center"><b>Good to drink?</b> Piper diagram, and each substance against its limit.</p>
    </td>
  </tr>
</table>

## 🚀 Installation

```bash
pip install "git+https://github.com/earthai-tech/watex@v2"
```

It needs **Python 3.11 or later** and [Git](https://git-scm.com). `pip install watex` alone gives version 0.3.

<details>
<summary><b>With conda, optional packages, and installation from the source</b></summary>

If your Python is older, conda makes an environment with a new one:

```bash
conda create -n watex python=3.12
conda activate watex
pip install "git+https://github.com/earthai-tech/watex@v2"
```

WATex works without these packages:

| Command | What it adds |
| --- | --- |
| `pip install pyproj` | Changes of coordinates, such as UTM to longitude and latitude |
| `pip install pygimli` | A second solver, to check a section |
| `pip install simpeg` | A third solver (Python 3.12 or later) |

To change the code:

```bash
git clone -b v2 https://github.com/earthai-tech/watex.git
cd watex
pip install -e ".[dev,docs]"
```

The [installation page](https://github.com/earthai-tech/watex/blob/v2/docs/source/install/installation.rst) lists the common problems.

</details>

## ⚡ Quick start

These examples run as they are, with data that come with WATex.

**Find the best station of a profile.** Give your own file instead, such as `"line1.csv"`, and exclude the places where nobody can drill:

```python
import watex as wx

profile = wx.datasets.load_gbalo(line=3)
erp = wx.ResistivityProfiling(constraints={360: "waste site"})
erp.fit(profile)

print(erp.summary())
erp.plot()
```

**Image the ground under a line.** Here the line is simulated, with a wet fracture and a pocket of clay. For yours, write `wx.IP().fit("line.dat")`:

```python
plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
mesh = wx.Mesh2D.from_survey(plan)
rho, charge = mesh.fill(700), mesh.fill(4)
rho[mesh.box(x=(40, 52), depth=(4, 40))] = 45  # wet fracture
clay = mesh.box(x=(95, 120), depth=(4, 15))
rho[clay], charge[clay] = 40, 70
ground = wx.Ground2D(mesh, rho, chargeability=charge)
line = ground.simulate(plan, noise=0.02, random_state=0)

ip = wx.IP().fit(line)
ip.plot(["section", "ip"])  # resistivity over chargeability
```

**Rank new sites.** The model learns from known boreholes, then gives each site its expected flow and its chance to pass a minimum:

```python
known = wx.datasets.load_bagoue().query("flow > 0")
learn = known.sample(320, random_state=0)
new = known.drop(learn.index).drop(columns="flow")

study = wx.GroundwaterExploration(
    features=["power", "magnitude", "shape", "type", "geology"],
    minimum_flow=1.0,  # m3/h
    random_state=0,
)
study.fit(learn)

sites = study.predict(new)  # the best site first
study.plot(sites.head(10))
```

<details>
<summary><b>Layers under a sounding, and the intervals of a section</b></summary>

```python
sounding = wx.datasets.load_boundiali()
ves = wx.VerticalSounding(n_layers=3).fit(sounding)
print(ves.summary())  # with 95 percent intervals
ves.plot()
```

An ERT section can say how sure it is. The usual section is one answer among many that explain the data, and `explore` looks for the others, in about a minute:

```python
ert = wx.ERT().fit(line)
ert.explore(random_state=0)
ert.zone(x=(40, 52), depth=(5, 12))  # low, median, high
ert.plot(["low", "high"])
ert.plot_chance(below=100)
```

</details>

<details>
<summary><b>Pumping tests and long-term yield</b></summary>

Three boreholes give 5 m3/h, but they are not equal:

```python
wx.specific_capacity(5, static_level=10, dynamic_level=[12, 20, 35])
# 2.5, 0.5 and 0.2 m3/h for each metre of drawdown
```

```python
import pandas as pd

field = pd.DataFrame(
    {
        "time": [1, 3, 10, 30, 100, 300, 1000, 2880],  # minutes
        "drawdown": [3.1, 3.5, 3.9, 4.3, 4.7, 5.1, 5.5, 5.9],
    }
)
test = wx.PumpingTest()  # or method="cooper_jacob", "recovery"
test.fit(field, pumping_rate=6)
test.long_term_yield(available_drawdown=7, years=10)  # 4.9 m3/h
```

</details>

<details>
<summary><b>Water quality and treatments</b></summary>

```python
analyses = pd.DataFrame(
    {
        "site": ["Well", "Spring"],
        "Ca": [62, 18],  # mg/L
        "Mg": [14, 5],
        "Na": [35, 9],
        "HCO3": [180, 80],
        "Cl": [30, 7],
        "SO4": [25, 5],
        "NO3": [75, 4],
        "F": [2.8, 0.2],
    }
)
water = wx.WaterQuality().fit(analyses)
water.exceedances_  # each limit passed, the worst first
water.treatment("home")  # what a family can use
water.plot()  # Piper diagram
```

</details>

<details>
<summary><b>Pipelines and plug-ins</b></summary>

A step is a function, and the last step is the method:

```python
def cut_peaks(profile):
    rho = profile["resistivity"]
    return profile.assign(resistivity=rho.clip(upper=1500))


pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(profile)
print(pipeline.summary())  # also says what each step did
```

Give the step a name to use it everywhere, or put it in a package of your own:

```python
wx.register_plugin("cut_peaks", cut_peaks)
wx.SurveyPipeline(["cut_peaks", "erp"]).fit(profile)
wx.show_plugins()  # all the names that you can use
```

`wx.SurveyFeatures` measures all your sites in one call, as the first step of a scikit-learn pipeline. See the guides on [pipelines](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/automation/pipeline.rst) and [plug-ins](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/automation/plugins.rst).

</details>

<details>
<summary><b>Without Python, in a terminal</b></summary>

```bash
watex example gbalo line.csv --line 3
watex erp line.csv --constraints 360=road --figure line.png
```

`watex --help` lists the commands. See the [command line](https://github.com/earthai-tech/watex/blob/v2/docs/source/cli/index.rst).

</details>

<details>
<summary><b>Follow a long calculation</b></summary>

```python
wx.ERT(verbose=1).fit(line)  # a progress bar
wx.set_options(verbose=0)  # the same choice for a whole script
```

`verbose=2` shows each iteration, and `3` the details.

</details>

## 🧭 Methods

One name for each question. The last column says what each method was tested on, so that you know how far to trust it.

| Question | Use | Tested on |
| --- | --- | --- |
| Which station of a profile? | [`ResistivityProfiling`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/resistivity/profiling.rst) | Field lines |
| Which layers under a point? | [`VerticalSounding`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/resistivity/sounding.rst) | Simulated and field soundings |
| What is under the line? | [`ERT`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/resistivity/ert.rst) | Exact solutions, pyGIMLi, SimPEG, field lines |
| What changed since the last survey? | [`TimeLapse`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/resistivity/monitoring.rst) | Simulated grounds |
| Water or clay? | [`IP`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/polarization/ip.rst) | Simulated grounds, a field line |
| How does it depend on the frequency? | [`SIP`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/polarization/sip.rst), [`SSIP`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/polarization/ssip.rst) | Simulated grounds, a field line |
| Where does the water flow? | [`SelfPotential`, `SPSection`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/polarization/self_potential.rst) | Simulated grounds |
| Can my survey see the target? | [`make_survey`, `Ground2D`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/planning/survey_design.rst) | Exact solutions |
| Is the section computed correctly? | [`ERT(solver="pygimli")`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/planning/solvers.rst) | Exact solutions |
| What do the rock samples say? | [`watex.petrophysics`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/planning/petrophysics.rst) | Simulated data |
| My simulator is too slow | [`Surrogate`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/planning/surrogate.rst) | Simulated data |
| How much can the borehole give? | [`PumpingTest`, `StepDrawdownTest`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/pumping.rst) | Simulated tests |
| Where is the ground permeable? | [`HydraulicSection`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/between_boreholes.rst) | Simulated grounds |
| Which layers are permeable? | [`MXS`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/permeability.rst) | 11 boreholes: not reliable yet in a new one |
| Is the water safe? | [`WaterQuality`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/water_quality.rst) | Simulated analyses |
| Which village first? | [`SupplyForecast`, `PriorityIndex`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/hydrogeology/supply.rst) | Simulated villages |
| Which flow can I expect? | [`GroundwaterClassifier`, `GroundwaterRegressor`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/prediction/learning.rst) | 431 boreholes of Bagoue |
| Where to drill first? | [`GroundwaterExploration`](https://github.com/earthai-tech/watex/blob/v2/docs/source/user_guide/prediction/exploration.rst) | 370 productive boreholes of Bagoue |

They share the same words: `fit` and `summary` everywhere, `plot` for the figures, and results that end with an underscore, such as `ves.resistivity_`. Learn one, and you can read the others.

> [!IMPORTANT]
> WATex helps to decide, and does not replace a hydrogeologist. A model trained in one region needs known boreholes of the next one before it can be trusted there.

## 📚 Documentation

It has a chapter for each method, the theory, the full API, and a [script for each method](https://github.com/earthai-tech/watex/tree/v2/docs/scripts) to start from with your own data (the `study_*.py` files). It is not online yet, so build it:

```bash
pip install -e ".[docs]"
sphinx-build docs/source docs/_build/html
```

Then open `docs/_build/html/index.html`.

<a id="coming-from-03"></a>

## 🔁 Coming from version 0.3

- Version 0.3 stays available with `pip install watex`, with its code on the [`v1` branch](https://github.com/earthai-tech/watex/tree/v1) and its [documentation](https://watex.readthedocs.io/en/0.3.3/) online.
- The names and some results of 2.0 are different. An old name stops your script with a message that gives the new one, and the [migration guide](https://github.com/earthai-tech/watex/blob/v2/docs/source/release_notes/migration.rst) shows each change. For the profile parameters of 0.3, use `ResistivityProfiling(method="watex1")`, for example with a model trained on them.
- The electromagnetic methods (EDI files, MT, CSAMT) are now in [pyCSAMT](https://github.com/earthai-tech/pycsamt).

## 📖 Citation

If WATex helps your research, please cite [Kouadio et al. (2023), *SoftwareX*](https://doi.org/10.1016/j.softx.2023.101367). `wx.cite()` prints this reference.

<details>
<summary><b>BibTeX, with the papers behind the methods</b></summary>

```bibtex
@article{kouadio2023,
  author  = {Kouadio, Kouao Laurent and Liu, Jianxin and Liu, Rong},
  title   = {{watex: machine learning research in water exploration}},
  journal = {SoftwareX},
  year    = {2023},
  volume  = {22},
  pages   = {101367},
  doi     = {10.1016/j.softx.2023.101367}
}
```

```bibtex
@article{kouadio2022,
  author = {Kouadio, Kouao Laurent and Kouame, Loukou Nicolas and Drissa, Coulibaly and Mi, Binbin and Kouamelan, Kouamelan Serge and Gnoleba, Serge Pacôme Déguine and Zhang, Hongyu and Xia, Jianghai},
  title = {{Groundwater Flow Rate Prediction From Geo-Electrical Features Using Support Vector Machines}},
  journal = {Water Resources Research},
  year = {2022},
  volume = {58},
  pages = {e2021WR031623},
  doi = {10.1029/2021WR031623}
}
```

```bibtex
@article{kouadio2025,
  author = {Kouadio, Kouao Laurent and Liu, Jianxin and Liu, Wenxiang and Liu, Rong},
  title = {{A mixture learning strategy for predicting aquifer permeability coefficient K}},
  journal = {Computers \& Geosciences},
  year = {2025},
  volume = {196},
  pages = {105819},
  doi = {10.1016/j.cageo.2024.105819}
}
```

</details>

## 🤝 Contributing and license

Bug reports, ideas and field data are welcome on the [issue tracker](https://github.com/earthai-tech/watex/issues). Before a pull request, read the [contributing page](https://github.com/earthai-tech/watex/blob/v2/docs/source/development/contributing.rst), then run:

```bash
pytest
ruff check .
```

Everyone follows the [Code of Conduct](https://github.com/earthai-tech/watex/blob/v2/CODE_OF_CONDUCT.md). WATex is free software under the [BSD-3-Clause license](https://github.com/earthai-tech/watex/blob/v2/LICENSE). The desktop application in the folder `sbc` has [its own license](https://github.com/earthai-tech/watex/blob/v2/sbc/LICENSE): 30 days free, then a key.

---

<p align="center">
  Developed by <a href="https://github.com/earthai-tech">earthai-tech</a>
  &nbsp;&mdash;&nbsp;
  Lead developer: <a href="https://lkouadio.com/">Laurent Kouadio</a>
</p>
