.. _changelog:

Changelog
=========

Every notable change, newest first. For what a version means for your work, read the
:ref:`release notes <release-notes>`. Choose one or more badges to see only their
entries:

.. rst-class:: wx-legend

- |Feature| a new capability
- |New| a new function or option
- |Enhancement| a better result
- |Fix| a corrected error
- |API Change| a new name or default
- |Breaking| read it before you upgrade
- |Docs| documentation
- |Build| |Tests| tools of the project

.. _changelog-2-0-0:

2.0.0
-----

*Not released yet.*

Added
~~~~~

.. rubric:: Surveys

- |Feature| :class:`~watex.ERT`: resistivity sections with topography, smooth or blocky.
- |Feature| :class:`~watex.IP`: sections of the polarization, to separate clay from water.
- |Feature| :class:`~watex.SIP` and :class:`~watex.SSIP`: sections with several
  frequencies, and the reading of ``.SRS`` recordings.
- |Feature| :class:`~watex.TimeLapse`: what changed under a line between two dates or
  more.
- |Feature| :class:`~watex.SelfPotential` and :class:`~watex.SPSection`: simple sources,
  and where the water leaves and arrives.
- |Feature| :func:`~watex.make_survey`, :class:`~watex.Mesh2D` and
  :class:`~watex.Ground2D`: the simulation of a survey.
- |New| :meth:`~watex.ERT.explore`, for ERT and IP: many sections that explain the same
  data, the interval of a zone and the chance of a value.
- |New| ``with_topography`` of :class:`~watex.ElectricalSurvey`,
  ``SpectralSurvey`` and ``SpreadSpectrumSurvey``: the same measurements on another
  ground, also with distances measured on the slope. Res2dinv files with such distances
  are read too.
- |New| ``constraints`` of :class:`~watex.ResistivityProfiling`: places where you cannot
  drill, with the reason.
- |New| Readers of field files: :func:`~watex.read_erp`, :func:`~watex.read_ves`,
  :func:`~watex.read_ert`, :func:`~watex.read_sip`, :func:`~watex.read_srs`,
  :func:`~watex.read_sp`, :func:`~watex.read_pumping`, :func:`~watex.read_flow_tests` and
  :func:`~watex.read_water`.

.. rubric:: Boreholes and water

- |Feature| :class:`~watex.PumpingTest` and :class:`~watex.StepDrawdownTest`: the
  properties of the aquifer, the losses of the borehole and its yield for years.
- |Feature| :class:`~watex.HydraulicSection`: the hydraulic conductivity between
  boreholes, from pumping tests and an ERT or IP section. :func:`~watex.simulate_flow_tests`
  helps to plan the tests.
- |Feature| :class:`~watex.WaterQuality`: checks an analysis, compares it with the limits
  for drinking and irrigation, and suggests treatments.
- |Feature| :class:`~watex.SupplyForecast` and :class:`~watex.PriorityIndex`: which villages
  will lack water in the next years, and where to act first.
- |Feature| :func:`~watex.write_water4all` and :func:`~watex.read_water4all`: files for the
  WATER4ALL-Africa platform, and from it.
- |Feature| ``watex.petrophysics``: Archie, Waxman-Smits, Cole-Cole and other laws of the
  rocks.

.. rubric:: Prediction

- |Feature| :class:`~watex.GroundwaterClassifier` and
  :class:`~watex.GroundwaterRegressor`: the flow of a borehole before it is drilled.
- |Feature| :class:`~watex.GroundwaterExploration`: from known boreholes to ranked sites.
- |Feature| ``watex.uncertainty``: an interval around every prediction.
- |Feature| ``solver="pygimli"`` or ``"simpeg"`` in :class:`~watex.ERT`, :class:`~watex.IP`,
  :class:`~watex.SIP` and :class:`~watex.SSIP`: the voltages of another program, as an option.
  See :ref:`guide-solvers`.
- |Feature| :class:`~watex.Surrogate`: a fast copy of a slow simulator, which also finds the
  parameters that explain a measurement.
- |New| :func:`~watex.validate_spatially` and :class:`~watex.SpatialBlockKFold`: scores in
  areas that the model did not see.

.. rubric:: Tools

- |Feature| ``verbose`` in every object with a ``fit``: a progress bar, each iteration,
  or the details. ``fit_history_`` keeps the steps. See :ref:`progress`.
- |New| :func:`~watex.api.current_tracker`: the same progress for your own methods.
- |New| :func:`~watex.api.listen`: each step of a calculation, for an application with
  windows, which can also stop it.
- |Feature| :ref:`The command watex <cli>`, to run the methods in a terminal. Each command has its
  page, and ``watex example`` writes a file to try it. :ref:`watex collect <cli-collect>` joins the surveys of many
  sites, and :ref:`cli-campaign` goes from the field files to the order in which to drill.
- |Feature| :ref:`SBC <app>`, a desktop application for soundings, profiles, ERT, IP, SIP
  and SSIP, with topography. No code is needed.
- |Feature| :class:`~watex.SurveyPipeline` and :class:`~watex.SurveyFeatures`: from field
  files to a model.
- |Feature| Plug-ins: :func:`~watex.show_plugins`, :func:`~watex.register_plugin` and
  :func:`~watex.check_plugin`.
- |New| :func:`~watex.cite` and :func:`~watex.show_methods`: the publication and the
  assumptions of each method.

Changed
~~~~~~~

- |Breaking| One pattern for every method: create, ``fit``, read the attributes that end
  with ``_``. The functions of 0.3 have :ref:`new names <migration>`.
- |API Change| Each public name of 0.3 answers: ``power``, ``magnitude``, ``shape``, ``type_``
  and ``sfi`` still work with a warning, and the others say what replaces them.
- |Breaking| Python 3.11 or later is needed.
- |API Change| The anomaly of a profile goes up to its shoulders, instead of three stations
  on each side. ``method="watex1"`` gives the numbers of 0.3.
- |API Change| The ohmic area is measured against the curve of a perfectly resistive
  basement. ``area_method="watex1"`` gives the old values.
- |Enhancement| :class:`~watex.MXS` uses its groups only when they agree with the measured
  permeabilities.
- |Enhancement| Soundings are drawn with a linear AB/2 axis, a logarithmic resistivity and
  a full grid.

Fixed
~~~~~

- |Fix| Soundings are really inverted, and each layer has a 95 percent interval.
  ``invertVES`` of 0.3 was only a sketch of the
  calculation.
- |Fix| The northing of station 980 in :func:`~watex.datasets.load_tankesse` is 895887. The
  published value, 894887, was a typing error.

Removed
~~~~~~~

- |Breaking| The electromagnetic methods, ``EM``, ``EMAP`` and ``MT``. They continue in
  `pyCSAMT <https://github.com/earthai-tech/pycsamt>`__.

Documentation and tools
~~~~~~~~~~~~~~~~~~~~~~~

- |Docs| A new section, :ref:`App <app>`, for the application SBC: a first inversion, and one
  page for each of its components, a :ref:`complete study <app-study>` with its files, and a page for the users of
  :ref:`IPI2Win, IX1D and RES2DINV <app-other-software>`.
- |Enhancement| SBC opens a sounding saved as ``.dat``, and a table with AB/2 beside the full MN.
- |Feature| SBC has a logo, a first picture with the steps of its start, and an installer for
  Windows with the license and the list of the installed files.
- |Breaking| SBC 0.4 has its own license: 30 days free, then a :ref:`license key <app-license>` from
  the author. WATex stays free, under the BSD 3-Clause license.
- |Enhancement| ``Help > About SBC`` has the tribute to Professor Sombo Boko Célestin. The first picture is simpler.
- |Docs| :ref:`app-report`: from the results of SBC to a report, with an example in Word.
- |Enhancement| The Excel files of SBC have a sheet with the settings and the versions, and the table
  of a line tells which blocks are in the figure.
- |Docs| The top of the home page is light in the light theme, with a button for SBC, the steps of
  a survey, and what is special in WATex.
- |Docs| A menu beside the logo opens the documentation of version 0.3.
- |Docs| Five new studies: :ref:`example-campaign`, :ref:`example-errors`,
  :ref:`example-leak`, :ref:`example-volume` and :ref:`example-salt`.
- |Docs| Four new pages of the user guide, :ref:`guide-pumping-steps`,
  :ref:`guide-monitoring-plan`, :ref:`guide-between-boreholes-plan` and
  :ref:`guide-learning-tuning`, and one on :ref:`figures-for-a-report`.
- |Docs| A new site: user guide, theory, glossary, API, and ten complete
  :ref:`examples <examples>`.
- |Docs| Two pages on soundings, :ref:`guide-sounding-curves` and
  :ref:`guide-sounding-layers`, and two on sections, :ref:`guide-ert-field` and
  :ref:`guide-ert-settings`.
- |Docs| Two pages on induced polarization, :ref:`guide-ip-field` and
  :ref:`guide-ip-clay`, and two on several frequencies, :ref:`guide-sip-frequencies` and
  :ref:`guide-ssip-cables`.
- |Docs| Two pages on self-potential, :ref:`guide-sp-field` and :ref:`guide-sp-resistivity`,
  one on the limits of a survey, :ref:`guide-survey-limits`, and one on the porosity of a
  section, :ref:`guide-petrophysics-section`.
- |Docs| Six pages that go further, from the borehole to the decision:
  :ref:`guide-pumping-limits`, :ref:`guide-water-file`, :ref:`guide-learning-surveys`,
  :ref:`guide-uncertainty-limits`, :ref:`guide-exploration-budget` and
  :ref:`guide-pipeline-campaign`.
- |Docs| The :ref:`user guide <user-guide>` shows each method with its name and its picture.
- |Docs| The :ref:`user guide <user-guide>` has six parts, with an outline whose chapters open.
- |Docs| A guide for the :ref:`migration <migration>` of a script of 0.3.
- |Docs| A new README, whose examples are tested.
- |Docs| Complete pages on :ref:`the other solvers <guide-solvers>` and on
  :ref:`their precision <guide-solvers-precision>`, with a script for your own line.
- |Docs| Complete chapters for every method: equations, all the views and options, and a
  script for your own data.
- |Docs| Two pages that go further with a profile: :ref:`guide-profiling-shapes` and
  :ref:`guide-profiling-line`.
- |Tests| Every example of the documentation is run as a test, and its output compared.
- |Tests| Each change is tested on Linux and Windows, with the oldest and the newest
  versions of the libraries.
- |Build| The package is described in ``pyproject.toml`` only.
- |Build| A pushed tag sends the package to TestPyPI, then to PyPI: see
  :ref:`release`. The coverage of the tests is on Codecov.
- |Build| Read the Docs builds this site from ``.readthedocs.yaml``.
