<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/readme/logo-dark.webp"/>
    <img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/readme/logo-light.webp" alt="WATex: water exploration in Python" width="520"/>
  </picture>
  <br/>
  <a href="https://github.com/earthai-tech/watex/actions/workflows/checks.yml?query=branch%3Av2"><img alt="Tests" src="https://github.com/earthai-tech/watex/actions/workflows/checks.yml/badge.svg?branch=v2"/></a>
  <a href="https://codecov.io/gh/earthai-tech/watex/tree/v2"><img alt="Coverage" src="https://codecov.io/gh/earthai-tech/watex/branch/v2/graph/badge.svg"/></a>
  <a href="https://pypi.org/project/watex/"><img alt="Version on PyPI" src="https://img.shields.io/pypi/v/watex?color=blue"/></a>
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

[**Documentation**](https://watex.readthedocs.io/en/latest/) ·
[Quick start](https://watex.readthedocs.io/en/latest/getting_started/quickstart.html) ·
[User guide](https://watex.readthedocs.io/en/latest/user_guide/index.html) ·
[Examples](https://watex.readthedocs.io/en/latest/examples/index.html) ·
[API](https://watex.readthedocs.io/en/latest/api/index.html) ·
[Changelog](https://watex.readthedocs.io/en/latest/release_notes/changelog.html)

</div>

Version 2.0 is a complete rewrite. Scripts of version 0.3 need changes: see [Coming from version 0.3](#coming-from-03).

## ✨ Highlights

- ⚡ **Electrical imaging**: profiles (ERP), soundings (VES) and 2D sections (ERT) with topography, from Res2dinv files, Excel or CSV.
- 🧲 **Polarization**: IP to separate clay from water, SIP over several frequencies, SSIP from the raw signals of the instrument, and natural voltages (SP).
- 🧠 **Machine learning**: flow classes, expected flow and permeability, scored in areas that the model never saw.
- 🎯 **Uncertainty**: intervals for layers, sections, flows and yields, and the chance that a site gives enough water.
- 💧 **Hydrogeology**: specific capacity, pumping and step tests, long-term yield, water quality against the WHO limits, and possible treatments.
- 🚰 **Treatment plants**: the best dose of a jar test, sensors that lie, and a dose of coagulant with its range.
- ⛏️ **Water of a mine**: how much enters the pit, which treatments in a row, which batches can leave, and the price of a cubic metre.
- 📡 **Stations in a river**: alerts when the water is not usual, probes corrected after each visit, and the battery that a station needs.
- ⛏️ **Quarries and ores**: volume, tonnes and grade as ranges, the next places to drill, and the charge and the zones of a blast near houses.
- 🚨 **Monitoring**: a dam or a landfill measured often, with alarms on its zones and a report to sign.
- 🏘️ **Water supply**: villages that will lack water, and which ones to help first.
- 🧪 **Planning**: simulate a survey before going to the field, to see whether it can find your target.
- 🔗 **Pipelines and plug-ins**: chain the steps from field files to a model, and add your own methods.

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://watex.readthedocs.io/en/latest/examples/water_or_clay.html"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/examples/hill_water_or_clay.png" alt="Resistivity and chargeability sections under a hill"/></a>
      <p align="center"><b>Water or clay?</b> Two zones conduct the current. Only the right one is polarized: it is clay.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://watex.readthedocs.io/en/latest/examples/map_of_sites.html"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/examples/bagoue_map.png" alt="Map of fifty sites and intervals of the ten best ones"/></a>
      <p align="center"><b>Where first?</b> Fifty sites of Bagoue ranked by their expected flow. The crosses are the measured flows.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/pumping.html"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/user_guide/pumping_and_step_tests.png" alt="A pumping test and a step test with their models"/></a>
      <p align="center"><b>How much, and for how long?</b> A pumping test for the aquifer, a step test for the borehole.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/water_quality.html"><img src="https://raw.githubusercontent.com/earthai-tech/watex/v2/docs/source/images/user_guide/water_piper_and_limits.png" alt="Piper diagram and each value against its limit"/></a>
      <p align="center"><b>Good to drink?</b> Piper diagram, and each substance against its limit.</p>
    </td>
  </tr>
</table>

## 🚀 Installation

```bash
pip install watex
```

or, with conda:

```bash
conda install -c conda-forge "watex>=2.3"
```

It needs **Python 3.11 or later**. With an older Python, `pip` installs version 0.3 without a warning. The [installation page](https://watex.readthedocs.io/en/latest/install/installation.html) explains conda, the optional packages and the common problems.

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

**Continue with the documentation**, whose examples are tested too:

| To do | Page |
| --- | --- |
| Read your own Excel, CSV or Res2dinv files | [Files from the field](https://watex.readthedocs.io/en/latest/getting_started/field_files.html) |
| Find the layers under a sounding | [Vertical sounding](https://watex.readthedocs.io/en/latest/user_guide/resistivity/sounding.html) |
| Say how sure a section is | [Resistivity tomography](https://watex.readthedocs.io/en/latest/user_guide/resistivity/ert.html) |
| Interpret a pumping test | [Pumping tests](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/pumping.html) |
| Check water and choose a treatment | [Water quality](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/water_quality.html) |
| Use the water that a mine pumps | [Water of a mine](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/mine_water.html) |
| Get an alert when a pollution passes | [Water stations](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/water_stations.html) |
| Find a dose of coagulant | [Jar tests](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/jar_tests.html) |
| Chain the steps, or add your own | [Pipelines](https://watex.readthedocs.io/en/latest/user_guide/automation/pipeline.html) and [plug-ins](https://watex.readthedocs.io/en/latest/user_guide/automation/plugins.html) |
| Work without Python, in a terminal | [Command line](https://watex.readthedocs.io/en/latest/cli/index.html) |
| Follow a complete study | [Examples](https://watex.readthedocs.io/en/latest/examples/index.html) and [tutorials](https://watex.readthedocs.io/en/latest/user_guide/tutorials/index.html) |

## 🧭 Methods

Each name links to its chapter. The last column says what the methods were tested on, so that you know how far to trust them.

| Subject | Use | Tested on |
| --- | --- | --- |
| Profiles and soundings | [`ResistivityProfiling`](https://watex.readthedocs.io/en/latest/user_guide/resistivity/profiling.html), [`VerticalSounding`](https://watex.readthedocs.io/en/latest/user_guide/resistivity/sounding.html) | Field data; soundings on simulated data too |
| Resistivity sections | [`ERT`](https://watex.readthedocs.io/en/latest/user_guide/resistivity/ert.html), [`TimeLapse`](https://watex.readthedocs.io/en/latest/user_guide/resistivity/monitoring.html) | Exact solutions and field lines; `TimeLapse` on simulated grounds |
| Polarization | [`IP`](https://watex.readthedocs.io/en/latest/user_guide/polarization/ip.html), [`SIP`](https://watex.readthedocs.io/en/latest/user_guide/polarization/sip.html), [`SSIP`](https://watex.readthedocs.io/en/latest/user_guide/polarization/ssip.html) | Simulated grounds and a field line |
| Self-potential | [`SelfPotential`, `SPSection`](https://watex.readthedocs.io/en/latest/user_guide/polarization/self_potential.html) | Simulated grounds |
| Planning and rock physics | [`make_survey`](https://watex.readthedocs.io/en/latest/user_guide/planning/survey_design.html), [`Surrogate`](https://watex.readthedocs.io/en/latest/user_guide/planning/surrogate.html), [`watex.petrophysics`](https://watex.readthedocs.io/en/latest/user_guide/planning/petrophysics.html) | Exact solutions and simulated data |
| Boreholes and aquifers | [`PumpingTest`, `StepDrawdownTest`](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/pumping.html), [`HydraulicSection`](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/between_boreholes.html) | Simulated data |
| Permeability | [`MXS`](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/permeability.html) | 11 boreholes: not reliable yet in a new one |
| Water and villages | [`WaterQuality`](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/water_quality.html), [`WaterPoints`, `SupplyForecast`, `PriorityIndex`](https://watex.readthedocs.io/en/latest/user_guide/hydrogeology/supply.html) | Simulated data |
| Prediction and choice of sites | [`GroundwaterClassifier`, `GroundwaterRegressor`](https://watex.readthedocs.io/en/latest/user_guide/prediction/learning.html), [`GroundwaterExploration`](https://watex.readthedocs.io/en/latest/user_guide/prediction/exploration.html) | Boreholes of Bagoue |

They share the same words: `fit` and `summary` everywhere, `plot` for the figures, and results that end with an underscore, such as `ves.resistivity_`. Learn one, and you can read the others.

> **Important:** WATex helps to decide, and does not replace a hydrogeologist. A model trained in one region needs known boreholes of the next one before it can be trusted there.

<a id="coming-from-03"></a>

## 🔁 Coming from version 0.3

Version 0.3 stays available with `pip install "watex==0.3.3"`, with its [code](https://github.com/earthai-tech/watex/tree/v1) and its [documentation](https://watex.readthedocs.io/en/0.3.3/). In 2.0, an old name stops your script with a message that gives the new one, and the [migration guide](https://watex.readthedocs.io/en/latest/release_notes/migration.html) shows each change. The electromagnetic methods (EDI files, MT, CSAMT) are now in [pyCSAMT](https://github.com/earthai-tech/pycsamt).

## 📖 Citation

If WATex helps your research, please cite [Kouadio et al. (2023), *SoftwareX*](https://doi.org/10.1016/j.softx.2023.101367). `wx.cite()` prints this reference, and the [references](https://watex.readthedocs.io/en/latest/resources/references.html) list the papers behind the methods.

<details>
<summary><b>BibTeX</b></summary>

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

</details>

## 🤝 Contributing and license

Bug reports, ideas and field data are welcome on the [issue tracker](https://github.com/earthai-tech/watex/issues). Before a pull request, read the [contributing page](https://watex.readthedocs.io/en/latest/development/contributing.html) and the [Code of Conduct](https://github.com/earthai-tech/watex/blob/v2/CODE_OF_CONDUCT.md).

WATex is free software under the [BSD-3-Clause license](https://github.com/earthai-tech/watex/blob/v2/LICENSE). SBC, the [desktop application](https://watex.readthedocs.io/en/latest/app/index.html), is a separate, paid program: [30 days free, then a key](https://watex.readthedocs.io/en/latest/app/files/license.html).

---

<p align="center">
  Developed by <a href="https://github.com/earthai-tech">earthai-tech</a>
  &nbsp;&mdash;&nbsp;
  Lead developer: <a href="https://lkouadio.com/">Laurent Kouadio</a>
</p>
