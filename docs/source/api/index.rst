.. _api:

API reference
=============

Surveys at a point or along a line
----------------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ResistivityProfiling
   ResistivityMap
   VerticalSounding
   SelfPotential
   plot_soundings

Sections of the ground
----------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ERT
   IP
   SIP
   SSIP
   SPSection
   SectionSettings
   KnownZone
   TimeLapse
   ZoneWatch
   MADF
   TargetSection
   WaterContent
   season_temperature

Seismic refraction
------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   read_refraction
   SRT
   join_sections
   JoinedSection
   make_refraction
   simulate_arrivals
   RefractionSurvey

Plan and simulate a survey
--------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   LineDesign
   make_borehole_survey
   join_surveys
   make_survey
   ElectricalSurvey
   Mesh2D
   make_site_survey
   join_sites
   SiteSurvey
   Ground2D
   Ground3D
   SpectralGround2D

Earth rods of a pylon or a building
-----------------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   earth_resistance

Boreholes and pumping tests
---------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   InflowDepth
   PumpingTest
   PitInflow
   StepDrawdownTest
   HydraulicSection
   simulate_flow_tests
   specific_capacity

Water quality
-------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   WaterQuality
   WaterSource
   IrrigationPlan
   LabCheck
   GroupComparison
   FieldEstimator
   SeawaterMixing

Water treatment plants
----------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   JarTest
   SensorCheck
   DoseCurve
   DoseAdvisor
   DosePlan
   AdviceReview
   TurbidityForecast
   TreatmentTrain
   BatchRelease
   WaterShares
   simulate_plant
   simulate_mine_water

Rivers and suspended matter
---------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   TurbidityCurve
   SedimentRating
   GapFiller
   SedimentFlux
   SedimentQuality
   ContaminantFlux
   FluxBudget

Stations that measure a water
-----------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   WaterWatch
   AlertReview
   ProbeCorrection
   StationNetwork
   StationPower
   simulate_station

Water supply of villages
------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   WaterPoints
   HouseholdSurvey
   WaterTrend
   SupplyForecast
   ServiceCost
   PriorityIndex
   write_water4all
   read_water4all

Predict and choose
------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   GroundwaterExploration
   GroundwaterClassifier
   GroundwaterRegressor
   MXS
   collect_features
   flow_classes
   permeability_classes
   Surrogate

Test a model
------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   validate_spatially
   validate_in_time
   validate_boreholes
   SpatialBlockKFold

Pipelines and plug-ins
----------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SurveyPipeline
   SurveyFeatures
   show_plugins
   register_plugin
   check_plugin

Read files
----------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   read_erp
   read_profiles
   read_gradient
   read_ves
   read_soundings
   read_ert
   read_ert_dates
   read_ert3d
   read_ert3d_dates
   write_ert
   write_ert3d
   read_sip
   read_srs
   read_syscal
   read_waypoints
   read_sp
   read_pumping
   read_flow_tests
   read_water
   read_plant
   read_station
   read_jar_tests
   read_boreholes
   read_river
   read_contaminants

Exchange with pyGIMLi and SimPEG
--------------------------------

See :ref:`guide-exchange`.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   to_pygimli
   from_pygimli
   to_simpeg
   from_simpeg
   write_model
   read_model
   SiteModel

Grids and files of Geosoft and ArcGIS
-------------------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   make_grid
   MapGrid
   export_map
   read_geosoft
   read_grid
   read_shapes
   read_map_links

Boreholes
---------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   Boreholes
   AssayControl

Ground in 3D
------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ERT3D
   IP3D
   VolumeSettings
   KnownVolume
   TimeLapse3D
   make_block
   make_drillholes
   Drillholes
   OreEstimate
   View3D
   GroundBlock
   QuarryEstimate
   TargetBodies

Blasts of a quarry
------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BlastVibration
   BlastSurroundings
   BlastZones
   PlantSites
   MapShift
   load_places
   load_relief
   BlastRules
   blast_rules

Draw several lines, or a map
----------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   plot_lines
   plot_map
   plot_profiles

Options and references
----------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   set_options
   set_plot_style
   apply_look
   get_options
   option_context
   show_methods
   cite

Progress of a calculation
-------------------------

For your own methods, in :mod:`watex.api`. See :ref:`new-method-progress`.

.. currentmodule:: watex.api

.. autosummary::
   :toctree: generated/
   :nosignatures:

   current_tracker
   listen
   tracked
   Tracker
   Tracked

Uncertainty
-----------

In :mod:`watex.uncertainty`.

.. currentmodule:: watex.uncertainty

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ConformalClassifier
   ConformalRegressor
   check_coverage

Rock properties
---------------

In :mod:`watex.petrophysics`.

.. currentmodule:: watex.petrophysics

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ArchieModel
   ColeCole
   DebyeDecomposition
   DoubleColeCole
   HavriliakNegami
   MaximumPhaseAngle
   SIPPermeabilityRegressor
   StretchedExponential
   SurfaceConductivityModel
   WaxmanSmitsModel
   archie

Data processing and statistics
------------------------------

.. currentmodule:: watex

.. autosummary::
   :toctree: generated/
   :nosignatures:

   DataProcessor
   DataStatistics

In :mod:`watex.processing`:

.. currentmodule:: watex.processing

.. autosummary::
   :toctree: generated/
   :nosignatures:

   SpreadSpectrumProcessor
   pseudorandom_signal
   shot_from_signals

Direct calculations
-------------------

In :mod:`watex.forward`.

.. currentmodule:: watex.forward

.. autosummary::
   :toctree: generated/
   :nosignatures:

   LayeredEarth

Example data
------------

In :mod:`watex.datasets`.

.. currentmodule:: watex.datasets

.. autosummary::
   :toctree: generated/
   :nosignatures:

   load_bagoue
   load_boundiali
   load_gbalo
   load_hongliu
   load_mara
   load_mara_samples
   load_semien
   load_tankesse

Write a method
--------------

In :mod:`watex.base`.

.. currentmodule:: watex.base

.. autosummary::
   :toctree: generated/
   :nosignatures:

   BaseSurveyModel

