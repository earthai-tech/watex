.. _changelog:

Changelog
=========

Every notable change, newest first. For what a version means for your work, read the
:ref:`release notes <release-notes>`.

.. rst-class:: wx-legend

- |Feature| a new capability
- |New| a new function or option
- |Enhancement| a better result
- |Fix| a corrected error
- |API Change| a new name or default
- |Breaking| read it before you upgrade
- |Docs| documentation
- |Build| |Tests| tools of the project

.. _changelog-2-4-0:

2.4.0
-----

*Not released yet*

Added
~~~~~

- |Feature| :func:`~watex.write_model` writes the sections, blocks, bodies, ore, quarries and boreholes for Leapfrog (``.omf``) and AutoCAD
  (``.dxf``). See :ref:`guide-mining`.
- |Feature| :func:`~watex.read_model` opens the files of Leapfrog (``.omf``) and of AutoCAD (``.dxf``): the ground under a line, the boreholes
  with their samples, and the rocks drawn on a section. See :ref:`guide-read-mining`.
- |Feature| :class:`~watex.LineDesign` compares the arrays and the spacings for a target before the field work: the time, the weakest signal and how often
  the section shows the target. See :ref:`guide-line-design`.
- |Feature| :class:`~watex.SRT` finds the velocity of the ground from the first arrivals of a seismic refraction line, and
  :func:`~watex.join_sections` reads it with the resistivity of the same line: the top of the rock with its range, and the kinds of ground. See
  :ref:`guide-refraction`.
- |New| :func:`~watex.read_refraction` reads the picked times from CSV, Excel or the ``.sgt`` files of pyGIMLi. :func:`~watex.make_refraction` and
  :func:`~watex.simulate_arrivals` prepare and simulate a line.
- |Feature| Water treatment plants: :class:`~watex.JarTest` finds the smallest dose of coagulant that makes a water clear, in one jar test or in
  hundreds. See :ref:`guide-jar-tests`.
- |Feature| :class:`~watex.SensorCheck` finds the stuck, saturated, jumping and drifting sensors of a plant. See :ref:`guide-plant-sensors`.
- |Feature| :class:`~watex.DoseAdvisor` advises a dose of coagulant with its range, and asks for a jar test when the water is new.
  :class:`~watex.DoseCurve` gives the simple curve. See :ref:`guide-dose-advice`.
- |Feature| :class:`~watex.DosePlan` gives the product, the pump, the stock, the cost and the lime of a dose, and
  :class:`~watex.AdviceReview` compares an advice with the operator. See :ref:`guide-plant-operation`.
- |Feature| :class:`~watex.TurbidityForecast` forecasts the turbidity some hours ahead, from the rain or a sensor upstream. See
  :ref:`guide-flood-forecast`.
- |Feature| :class:`~watex.PitInflow` estimates the water that a mine must pump out of its pit, and how much the wells around it fall. See :ref:`guide-pit-inflow`.
- |Feature| :class:`~watex.WaterSource` finds the value of each substance that a treatment must be built for, from some samples of two seasons. See :ref:`guide-water-source`.
- |Feature| :class:`~watex.TreatmentTrain` calculates the water after several treatments in a row, with its waste, and proposes trains. See :ref:`guide-treatment-train`.
- |Feature| :class:`~watex.BatchRelease` releases, holds or rejects each batch of treated water. See :ref:`guide-batch-release`.
- |Feature| :class:`~watex.WaterShares` shares a flow between its uses, and :class:`~watex.IrrigationPlan` checks the area, the salt and the metals of a field. See
  :ref:`guide-water-shares`.
- |Feature| :class:`~watex.ServiceCost` finds the price of a cubic metre, the flow that covers the costs and the chance of a loss. See :ref:`guide-service-cost`.
- |Feature| :class:`~watex.WaterWatch` follows the probes of a station and gives a state to each measurement: green, orange, red or grey. It writes the texts of the alerts and the
  rules for the board. See :ref:`guide-water-alerts`.
- |Feature| :class:`~watex.AlertReview` counts the false alerts and the events that were missed, with their range. See :ref:`guide-water-alerts`.
- |Feature| :class:`~watex.ProbeCorrection` corrects a dirty probe from the readings of each visit, and rates the record. See :ref:`guide-probe-correction`.
- |Feature| :class:`~watex.StationNetwork` finds the time of the water between stations, and the part of the river where a pollution came in. See :ref:`guide-station-network`.
- |Feature| :class:`~watex.StationPower` finds the battery and the solar panel that a station needs. See :ref:`guide-station-power`.
- |New| :func:`~watex.io.read_station` reads the files and the messages of a station, in CSV, Excel or JSON. It removes the wrong dates and joins the repeated messages.
- |New| :class:`~watex.SensorCheck` reads a station too, with ``site``, and :class:`~watex.ServiceCost` counts stations with ``unit="station"``.
- |New| Commands for the :ref:`stations <cli-stations>`: ``water-watch``, ``probe-correction``, ``station-network`` and ``station-power``.
- |New| :func:`~watex.simulate_station` invents a station, to learn the tools. ``watex example station`` writes its files.
- |New| ``WaterQuality.uses`` compares a sample with the limits for drinking, irrigation, cattle and a discharge. See :ref:`guide-water-uses`.
- |New| :func:`~watex.io.read_water` reads cyanide, beryllium, cobalt, lithium, molybdenum, vanadium, free chlorine and suspended solids. An empty cell written as
  ``None`` is accepted.
- |New| Commands for the :ref:`water of a mine <cli-mines>`: ``pit-inflow``, ``water-source``, ``treatment-train``, ``batches``, ``irrigation`` and ``service-cost``. ``watex water --uses``
  gives the uses of each sample.
- |New| :func:`~watex.simulate_mine_water` invents the water of a mine, to learn the tools. ``watex example mine-water`` writes its files.
- |New| Commands :ref:`watex jar-tests <cli-jar-tests>`, :ref:`plant-sensors <cli-plant-sensors>`, :ref:`dose <cli-dose>` and
  :ref:`flood-forecast <cli-flood-forecast>`.
- |New| :func:`~watex.validate_in_time` tests any model day after day, with the past only.
- |New| ``ConformalRegressor.update`` adds the errors of new results to the known ones.
- |New| :func:`~watex.io.read_plant` and :func:`~watex.io.read_jar_tests` read these files, in French or in English.
- |New| :func:`~watex.simulate_plant` invents a plant on a tropical river, to learn the tools. ``watex example plant`` writes its files.
- |Docs| The equations of the alerts and of the probes, in :ref:`theory-water-alerts`.
- |Docs| A complete study, :ref:`example-water-station`, and two scripts for your own station, ``study_water_station.py`` and ``test_water_alerts.py``.
- |Docs| A complete study, :ref:`example-mine-water`, and a script for your own water, ``study_mine_water.py``.
- |Docs| A complete study, :ref:`example-dose-flood`, and a script for your own plant, ``study_treatment.py``.
- |Docs| :ref:`installation` explains conda better, and says that conda-forge still has version 0.3.

.. _changelog-2-3-0:

2.3.0
-----

*1 January 2027*

Added
~~~~~

- |Feature| ``style="sharp"`` of :class:`~watex.ERT` and of the IP methods: few limits, of any contrast. A strong rock under a weathered
  layer is no longer made weaker than the measurements say. See :ref:`guide-ert-strong-rock`.
- |Feature| :class:`~watex.Boreholes` holds the boreholes of a site, for water or for ore: it reads the tables, lists every error with its depth,
  draws logs and lines, and gives the tables to the other methods. See :ref:`guide-boreholes`.
- |Feature| Water boreholes: :meth:`~watex.Boreholes.plot_well` draws the technical sheet, and :meth:`~watex.Boreholes.check_screens` compares the
  screens with the inflows. See :ref:`guide-borehole-water`.
- |Feature| Boreholes for ore: rich intervals with their true thickness, quality of the core, and :class:`~watex.AssayControl` for the standards,
  the blanks and the duplicates. See :ref:`guide-borehole-ore`.
- |Feature| Geotechnical coring for quarries: :meth:`~watex.Boreholes.describe_core` describes each run of core, and
  :meth:`~watex.Boreholes.find_sound_rock` finds where the good rock begins, for :class:`~watex.QuarryEstimate`. See :ref:`guide-borehole-quarry`.
- |Feature| Shapes on a map of lines: :class:`~watex.ResistivityMap` reads the shape and the type of every anomaly, joins those that continue from
  line to line, and finds contacts between two rocks. ``plot(kind="shapes")`` and ``plot(kind="types")`` draw them. See
  :ref:`guide-profiling-several-lines`.
- |New| :func:`~watex.plot_profiles` draws several ERP lines at their places on one map.
- |New| ``isolines`` of :func:`~watex.plot_map`: lines of equal resistivity, for an iso-resistivity map.
- |Docs| The :ref:`four types of an anomaly <guide-profiling-shapes>` in pictures, as the seven shapes.
- |Enhancement| :func:`~watex.make_drillholes` understands ``XCOLLAR``, ``YCOLLAR``, ``ZCOLLAR``, ``AZ`` and ``TD``.
- |New| ``error="auto"`` of :class:`~watex.ERT` finds the error of the measurements, and ``error_`` gives it.
- |New| :meth:`~watex.ERT.hide_measurements` hides some measurements and predicts them, to compare settings on your own line.
- |New| :meth:`~watex.ERT.trim` leaves out the measurements that no ground explains, for ERT, IP and SIP, and inverts again. See
  :ref:`guide-processing-trim`.
- |New| Step ``weak_signal`` of :class:`~watex.DataProcessor` rejects the values with a small voltage or current.
- |New| ``cooling``, ``sharpness`` and ``edge`` of :class:`~watex.SectionSettings`.
- |New| ``fine_drawing`` of :func:`~watex.set_options` draws sections, maps and the ground with smooth curves, for a large print.
- |New| ``section_dots`` of :func:`~watex.set_options` draws rows of points that help to read a section: at round elevations
  (``"elevation"``) or depths (``"depth"``), at the measurements (``"measured"``), or as in RES2DINV (``"res2dinv"``). See
  :ref:`guide-ert-dots`.
- |Docs| Six more studies in the :ref:`examples <examples>`: a long line :ref:`over hills <example-hills>`, the :ref:`piers of a bridge <example-bridge>` in a river, a
  :ref:`cavity between two boreholes <example-cavity>`, the :ref:`leachate to pump <example-leachate>` from a landfill, a pit of :ref:`buried waste <example-waste>` in 3D, and
  :ref:`boreholes against a section <example-boreholes>`.
- |Docs| The 3D pages of :class:`~watex.View3D` that turn with the mouse are at the top of :ref:`guide-view3d`, and in the new study
  :ref:`example-parallel`, with the resistivity and the chargeability of the same lines.
- |Docs| :ref:`guide-ert-real-hills`: two long lines with topography, from published data, beside the sections of pyGIMLi.
- |Docs| :ref:`guide-ert-res2dinv`: five real lines beside their published sections, and the options of WATex that give each kind of section.
- |Feature| :class:`~watex.TargetSection`: leachate in a landfill, or another target, from the resistivity and the polarization together, with
  limits, with types of ground or with wells. :meth:`~watex.TargetSection.check_wells` hides each well in turn. ``watex target`` does it in a terminal. See :ref:`guide-target`.
- |New| After ``ip.explore()``, :class:`~watex.TargetSection` gives the ``chance`` of each block and the range of the area, ``area_``. See :ref:`guide-target-chance`.
- |Feature| :class:`~watex.WaterContent`: how much water a waste or a soil holds, with a range, from the resistivity, the leachate and the temperature. Samples from boreholes make the range smaller, and
  :meth:`~watex.WaterContent.check_samples` hides each borehole in turn. ``watex water-content`` does it in a terminal. With a chargeability, it takes away the current along the grains. See :ref:`guide-water-content`.
- |Feature| :class:`~watex.TimeLapse` follows the polarization too, with ``TimeLapse(IP())``, and :class:`~watex.ZoneWatch` raises alarms on it with ``value="polarization"``. ``ip_change_error`` is the usual difference of the
  chargeability between two surveys of the same day. See :ref:`guide-monitoring-landfill`.
- |Feature| ``TimeLapse.fit(temperatures=)`` takes away the effect of the season. :func:`~watex.season_temperature` estimates the temperature of the ground at each date.
- |Feature| :func:`~watex.read_ert` reads the other parts of a Res2dinv file: the fixed regions, the known limits between layers, the floating
  electrodes, the coordinates, the remote electrodes and the percent frequency effect. :class:`~watex.ERT` uses what the file says of the ground. See :ref:`guide-ert-res2dinv-file`.
- |Feature| Electrodes on the bottom of a river, a lake or the sea: :meth:`ElectricalSurvey.with_water <watex.ElectricalSurvey.with_water>` says where the water is, and
  :class:`~watex.ERT`, the IP methods and :class:`~watex.Ground2D` count it. Files of Res2dinv give it by themselves. See :ref:`guide-ert-water`.
- |Feature| Electrodes in boreholes, alone or with electrodes on the ground: :func:`~watex.read_ert` reads them from a table, Res2dinv or pyGIMLi,
  :func:`~watex.make_borehole_survey` prepares the measurements, and :class:`~watex.ERT`, the IP methods, :class:`~watex.TimeLapse` and :class:`~watex.Ground2D` count their
  depths. ``buried`` and ``depth`` of :class:`~watex.ElectricalSurvey` say where they are. See :ref:`guide-ert-electrodes-in-boreholes`.
- |Feature| Electrodes beside the line, as in the equatorial dipole-dipole and the offset pole-dipole: columns ``a_aside`` to ``n_aside`` of a table, or arrays 8 and 10 of
  Res2dinv. ``beside`` and ``aside`` of :class:`~watex.ElectricalSurvey` say where they are. See :ref:`guide-ert-electrodes-beside`.
- |New| :func:`~watex.join_surveys` joins the parts of a line that were measured one after the other. See :ref:`guide-ert-long-lines`.
- |New| :meth:`ERT.save_section <watex.ERT.save_section>` writes a section as a grid of Surfer or as a table, and ``ert.plot("conductivity")`` draws the conductivity. See :ref:`guide-ert-export`.
- |New| :meth:`ERT.find_rock <watex.ERT.find_rock>` finds the top of the rock, or of a conductive layer, along one section. See :ref:`guide-ert-find-rock`.
- |Docs| :ref:`faq`: 50 short answers about WATex and SBC. Ask with your own words, in English or in French. The bar at the top has a link to
  the questions on Stack Overflow.
- |Docs| This page has a search box. It also keeps the changes of one kind, of one version, or since the version that you have, and its address
  keeps your search.
- |Docs| The Methods Gallery of the home page has twenty plots, twelve of them from field measurements. They move only when you choose one.
- |Docs| The tools of the home page have three more families: boreholes, sites to watch, and the rock of quarries and mines.
  They are nine short blocks: the links of one block show when you open it.
- |Docs| "From the field to the borehole" on the home page is smaller: one drawing at a time, and one sentence for each of the five
  steps. The numbers are in :ref:`app-study`.
- |Docs| "Proven in the field" on the home page has four small cards: a number, what the ground or a published study showed, and the links to
  the study and to the paper. The large figures are in the pages of the studies.
- |New| :func:`~watex.read_ert` reads the metal factor of a Res2dinv file, as a chargeability.
- |Feature| :func:`~watex.read_ert` and :func:`~watex.read_syscal` read the ``.binx`` files of Prosys III. ``read_ert(path, line=4)`` takes one line of a Syscal file that has several.
- |Feature| The step ``ip_errors`` of :class:`~watex.DataProcessor` gives each chargeability its own error from its decay curve, and :class:`~watex.IP` uses it (``chargeability_error``). A poor IP value counts
  less, and its resistivity stays. See :ref:`guide-processing-ip-errors`.
- |New| ``fit_log_`` of :class:`~watex.IP` says when the section has a chargeability far above all the good measurements.
- |New| :func:`~watex.read_ert_dates` reads a Res2dinv file with several dates, and :class:`~watex.TimeLapse` takes it.
- |New| :meth:`TimeLapse.section <watex.TimeLapse.section>` gives one date to another method. ``watex timelapse`` has ``--ip`` and ``--temperatures``.
- |Feature| :class:`~watex.ERT3D` takes electrodes in all directions: on a grid, on crooked paths, anywhere on the map. :func:`~watex.make_site_survey`, :class:`~watex.Ground3D` and
  :func:`~watex.join_sites` prepare such a :class:`~watex.SiteSurvey`. See :ref:`guide-volume-sites`.
- |Feature| :func:`~watex.read_ert3d`, :func:`~watex.read_ert3d_dates` and :func:`~watex.write_ert3d` read and write the files of RES3DINV, with their known regions, limits, water, tank, casings and IP.
- |Feature| :func:`~watex.to_pygimli` and :func:`~watex.to_simpeg` send surveys, sections and volumes to these programs, and :func:`~watex.from_pygimli` and
  :func:`~watex.from_simpeg` read their data and their sections. See :ref:`guide-exchange`.
- |Feature| :func:`~watex.write_ert` writes a line or a site for RES2DINV, RES3DINV, pyGIMLi, BERT, SimPEG or UBC-GIF, and ``watex convert`` does it in a terminal.
- |New| :func:`~watex.read_ert`, :func:`~watex.read_ert3d` and every ``fit`` for ERT and IP take the objects of pyGIMLi and SimPEG, and ``.obs`` files.
- |New| :func:`~watex.read_ert` reads the errors of the polarization in the files of Res2dinv and pyGIMLi.
- |Docs| :ref:`guide-volume-res3dinv`: a real site with the published volume of RES3DINV, beside that of WATex.
- |Feature| :class:`~watex.VolumeSettings` and :class:`~watex.KnownVolume`: known zones, top of the rock and faults, layers, smoothing and limits of a 3D inversion. See :ref:`guide-volume-settings`.
- |New| :meth:`ERT3D.find_reach <watex.ERT3D.find_reach>` tells how deep the measurements decide the volume, and ``block_`` has its ``resolution``.
- |Feature| Boreholes, metal casings, water and tanks in 3D. See :ref:`guide-volume-boreholes`.
- |Feature| :class:`~watex.TimeLapse3D` follows a site from one date to the next, for the resistivity and the IP. See :ref:`guide-volume-dates`.
- |New| :meth:`GroundBlock.plot_depths <watex.GroundBlock.plot_depths>` draws maps of a volume at several depths.

.. rubric:: SBC, the desktop application

- |Feature| SBC 0.47: :ref:`maps of ERP lines <app-map>` with isolines, profiles and :ref:`shapes that continue <app-map-shapes>`, a
  :ref:`sheet to print <app-print-sheet>` with a scale and a title block, and measurements for :ref:`other programs <app-export-to>`.
- |Feature| SBC 0.46: a column of :ref:`kinds of work <app-works>`, each with its own tools and examples, the :ref:`self-potential <app-sp>`, and
  the :ref:`boreholes <app-boreholes>` for water and for ore.
- |Feature| SBC 0.45: :ref:`water over the electrodes <app-water>`, :ref:`electrodes in boreholes or beside the line <app-borehole-electrodes>`,
  :ref:`joined parts of a line <app-join-parts>`, and the :ref:`top of the rock <app-top-of-rock>`.
- |Feature| SBC 0.44: :ref:`landfills <app-landfill>`, with the leachate, the water of the waste and the ranges.
- |Feature| SBC 0.43: :ref:`kinds of sections <app-section-kinds>` and their :ref:`comparison <app-compare-kinds>` with hidden measurements.
- |New| SBC 0.42: an academic and a company :ref:`license <app-license>`.
- |Enhancement| SBC 0.41.1: a clearer window, with the :ref:`tools in groups <app-toolbar>`.
- |API Change| An older SBC does not open a project that uses the new methods.

Changed
~~~~~~~

- |Enhancement| :class:`~watex.ERT3D` can invert large sites over hills: one with 577 electrodes, which did not fit in 15 GB, now needs 8 GB and about 5 minutes. See :ref:`guide-volume-large`.
- |Enhancement| When a ground is difficult, :class:`~watex.ERT3D` decreases the smoothing in smaller steps. Its volumes differ a little from those of 2.2, and are simpler. In the tutorial :ref:`tutorial-gravel`, the base of the
  gravel is 0.5 to 2 m too deep instead of 2 to 4 m.
- |Enhancement| :class:`~watex.ERT` needs less memory for long lines: 1.4 GB instead of 3.3 GB for 200 electrodes, and a little less time. The sections are the same.
- |Enhancement| ``fit_log_`` of :class:`~watex.ERT` says when a large ``error`` can hide the deep layers.
- |Enhancement| ``IP.explore`` finds each polarization with its own resistivity, so its ranges hold the error of both. A row of ``ip_sections_`` now goes with the same row of ``sections_``.

Fixed
~~~~~

- |Fix| :func:`~watex.read_ert` refused the ``.bin`` file of a Syscal when its line was not at y = 0.
- |Fix| The figure of a processed line failed for an error that a step had given, because it did not exist before.
- |API Change| With IP, the deviation in a Syscal file is that of the chargeability in mV/V. WATex took it for that of the resistivity in %, and said that good readings were poor. The column is now
  ``ip_deviation``, and ``max_deviation`` is refused for these files.
- |Fix| :func:`~watex.read_ert` left out the fixed regions, the known limits and the water of a Res2dinv file without saying it. It uses them now.
- |Fix| When the topography of a Res2dinv file has horizontal distances (number 1), those of the electrodes follow the slope, as the manual of Res2dinv says. WATex took
  them as horizontal. On a slope of 10 degrees, the line was 1.5 % too long.
- |Fix| Some Res2dinv files with electrodes in a borehole were read as if all the electrodes were on the ground.
- |Fix| A line of BERT with its elevation in ``y`` and only zeros in ``z`` was read as flat ground. :func:`~watex.read_ert` now reads its topography.
- |Fix| :func:`~watex.read_ert` kept the sign of the phase of a file of pyGIMLi or BERT, where a polarized ground is positive. It is now negative, as everywhere in WATex.
- |Docs| The page about :ref:`IP <guide-ip>` said that only clay is clearly polarized. In a landfill, leachate is often polarized too.

.. _changelog-2-2-0:

2.2.0
-----

*27 December 2026*

Added
~~~~~

- |Feature| :class:`~watex.QuarryEstimate`: the volume of good rock in a quarry as a range, from ERT lines and boreholes, with the
  permit, the sides and the floor of the pit, the ground to take away and the tonnage.
  :meth:`~watex.QuarryEstimate.plan_boreholes` proposes the next places to drill, also when no borehole exists, and ``plot`` draws the rock and the pit in 3D. See :ref:`guide-quarry`.
- |Feature| :class:`~watex.BlastVibration`: the speed of the ground after a blast, and the charge that keeps the next houses safe, with
  or without recorded blasts. :class:`~watex.BlastRules` has the limits of a country or a company, and :func:`~watex.blast_rules` those that WATex knows. See :ref:`guide-blasting`.
- |Feature| :class:`~watex.OreEstimate`: the tonnes, the grade and the metal of an ore body as ranges, from IP lines and boreholes with
  assays, for one cut-off grade or many. :meth:`~watex.OreEstimate.plan_boreholes` proposes the next boreholes, and :meth:`~watex.OreEstimate.hide_boreholes` tests the estimate. See :ref:`guide-ore`.
- |New| :func:`~watex.make_drillholes` reads the collars, the directions and the assays of boreholes, and checks them.
- |Feature| :func:`~watex.load_places` and :class:`~watex.BlastSurroundings`: the houses, roads and water around a quarry from free maps, their
  distance with its error, what the rules allow, and the places to check on the field. See :ref:`guide-blasting`.
- |Feature| :class:`~watex.BlastZones`: how far to take away the people and the machines before a blast, for the rocks that fly, the
  vibration and the air, and ``write_report``: a page to check and sign. :class:`~watex.BlastRules` has the new ``people_distance``, for the number of your national regulation. See :ref:`guide-blasting`.
- |Feature| :class:`~watex.PlantSites`: places for the crusher, the stocks and the camp of a quarry, and the way of the trucks, with the
  part of the draws where each place stays among the best. :func:`~watex.load_relief` reads the elevation of the ground from a free map. See :ref:`guide-blasting-plant`.
- |Feature| :class:`~watex.MapShift`: how far a map is from the GPS, from three marks or more, with the marks to measure again. It finds
  the crossings of roads by itself, and corrects the places. See :ref:`guide-blasting-shift`.
- |Feature| :class:`~watex.ZoneWatch`: alarms on the zones of a line that is measured often, such as on a dam. Each zone learns its usual
  range, the effect of the rain on all the line is taken away, and ``write_report`` makes a page to check and sign. See :ref:`guide-monitoring-alarms`.
- |New| ``TimeLapse.add``: one more date, without a new calculation of the others.
- |New| :func:`~watex.read_ert` reads the files ``.data`` and ``.ohm`` of pyGIMLi and BERT, with their units.
- |New| :func:`~watex.read_ert` reads the chargeability in several windows of time that ABEM writes in Res2dinv files, and the elevations written
  beside the electrodes.
- |New| ``limit_factor`` of :class:`~watex.TargetBodies`: how far your limits can be from the right ones.

.. rubric:: SBC, the desktop application

- |Feature| SBC 0.41: a :ref:`report in Word or PDF <app-report-write>`, with the figures, the settings and the signatures, and the
  :ref:`history <app-history>` of each project.
- |Feature| SBC 0.40: :ref:`Monitoring <app-monitoring>` of a dam, a tailings storage or a landfill, with the zones in alarm and a report to sign.
- |New| SBC 0.39: four :ref:`looks for the curve of the misfit <app-misfit-look>` of an inversion, with its goal.
- |Feature| SBC 0.38: :ref:`places for the plant <app-quarry-plant>` of a quarry, and :ref:`marks of the GPS <app-quarry-shift>` that correct the free map.
- |Feature| SBC 0.37: the :ref:`zones to empty before a blast <app-quarry-zones>`, with the rocks that fly and a report to sign.
- |Feature| SBC 0.36: the :ref:`map in the field <app-space-field>`, kept on the computer, with a tool to measure and to place a line without a GPS.
  :ref:`Share the map <app-space-share>` with Google Earth, a GPS or QGIS.
- |Feature| SBC 0.35: the :ref:`map shows the results <app-space-ground>`, such as the ground at each depth and the places to drill.
- |Feature| SBC 0.34: :ref:`Ore <app-ore-grade>`, the tonnes, the grade and the metal as ranges, with the next boreholes.
- |Feature| SBC 0.33: the :ref:`map of the project <app-space>` on the Earth, and one :ref:`coordinate system <app-coordinates>` for all its data.
- |Feature| SBC 0.31: :ref:`Quarry <app-quarry>`, the volume of the rock as a range, the houses and roads around, and the charge of the blasts.
- |API Change| An SBC before 0.40 does not open a project that has a monitoring.

Changed
~~~~~~~

- |API Change| ``volume_low_`` and ``volume_high_`` of :class:`~watex.TargetBodies` suppose that the limits that no borehole corrected are
  right within a factor of 1.5, so the interval is wider. ``limit_factor=1`` gives the old one.
- |Enhancement| :class:`~watex.ERT3D` and :class:`~watex.IP3D` name in ``fit_log_`` the electrodes that seem to have a bad contact. On
  simulated ore, a single one turned the slope of the body, and its proposed borehole started from the wrong side.
- |Fix| :class:`~watex.TimeLapse` stopped too early when the change was small, such as the drying of the soil. On a simulated dam, the largest misfit
  goes from 4.5 to 1.0 percent.
- |Fix| The interval of :meth:`~watex.ERT.explore` was too sure on real ground, for ERT and IP. The comparison with probes in the ground showed it. It now holds two families of
  sections, so it is wider where the data can not decide: see :ref:`the two beliefs <theory-two-beliefs>`. Calculate your intervals again before a report.
- |Docs| :ref:`guide-real-boreholes`: the resistivity of WATex against the one measured in the ground, at 13 places of two sites.
- |Docs| Theory: the :ref:`rock volume of a quarry <theory-quarry>` and the :ref:`grade and tonnage of an ore <theory-ore-grade>`, with their equations,
  their uncertainty and their references.
- |Docs| A video at the top of the :ref:`user guide <user-guide>`. It opens in a box over the page.
- |Docs| :ref:`publications` shows each paper as a card, with a button that copies its BibTeX entry.

Fixed
~~~~~

- |Fix| With ``boreholes``, :class:`~watex.TargetBodies` took a resistive soil or laterite at the surface for the rock below it, and corrected
  the limit in the wrong direction. It now leaves out this ground when no borehole met the target at the surface.

.. _changelog-2-1-0:

2.1.0
-----

*25 December 2026*

Added
~~~~~

.. rubric:: Soundings and profiles

- |Feature| :meth:`VerticalSounding.interpret <watex.VerticalSounding.interpret>`: the ground of each layer, the depth of
  the rock with its interval, and the protection of the water. See :ref:`guide-sounding-interpretation`.
- |Feature| :meth:`ResistivityProfiling.interpret <watex.ResistivityProfiling.interpret>`: all the anomalies of a line,
  ranked, and the zones where its level changes. See :ref:`guide-profiling-interpretation`.
- |New| ``VerticalSounding(n_layers="auto")`` chooses the number of layers, ``robust=True`` gives less weight to spikes, and
  ``fixed`` keeps the values of a borehole.
- |New| ``equivalents`` and ``smooth`` of a sounding, and views of the model, the ground and the conductance in ``plot``.
- |New| ``smooth``, ``line_color`` and ``line_style`` for the figures of a profile.
- |New| :func:`~watex.plot_soundings` draws several soundings in one figure.
- |New| Five grids for the sounding curves, and your own colors of the axes for soundings and profiles: ``grid``,
  ``axis_color`` and the options ``curve_grid`` and ``axis_color`` of :func:`~watex.set_options`. See :ref:`figures-grids`.
- |New| ``shape`` of the sounding curves, and the option ``curve_shape``: decades of resistivity 1.5 times as long as those of
  AB/2 (``"tall"``, the default), equal decades, whole decades of logarithmic paper, or your own ratio. ``watex ves`` has
  ``--shape``. The ohmic area does not change. See :ref:`figures-shapes`.
- |New| ``yscale="log"`` draws a profile with a logarithmic resistivity, and the option ``profile_scale`` does it for all the
  profiles. ``watex erp`` has ``--yscale``. See :ref:`guide-profile-log`.
- |API Change| A sounding is drawn with a logarithmic AB/2 axis and a dotted grid. ``plot(xscale="linear", grid="light")``
  gives the old figure.
- |New| ``watex erp`` and ``watex ves`` have ``--interpret`` and ``--axis-color``, and ``watex ves`` has ``--grid``.

.. rubric:: Look of the figures

- |API Change| All the figures have the same look: open black axes with arrows, which cross at zero, closed axes for the
  soundings, and letters that come with WATex. ``set_options(look="plain")`` gives the old figures. See :ref:`figures-look`.
- |New| ``set_options(look="x1d")`` closes the axes in blue, with ticks on the four sides. A dict changes a part of a look.
- |New| :func:`~watex.apply_look` gives this look to your own figures of Matplotlib.
- |API Change| The lines and the measured points are dark blue. The new option ``line_color`` changes this color for all the figures.
- |New| The option ``points`` changes the measured points, and so does ``points`` of :func:`~watex.plot_map` and
  :meth:`GroundwaterExploration.plot <watex.GroundwaterExploration.plot>`.
- |New| Measured against predicted flows have the fitted line y = ax + b, its R², and the R² of the predictions. ``fit`` or the option
  ``fit_line`` changes or removes them.

.. rubric:: Data processing

- |Feature| :class:`~watex.DataProcessor`: correct and edit the data before the inversion, step by step, with undo,
  redo, a history and a recipe for the next line.
- |Feature| Soundings: spikes, rises over 45 degrees, jumps of MN, range of AB/2, smoothing and regular AB/2.
- |Feature| Profiles: spikes, missing stations, trend, smoothing, regular stations, and a line that is moved, scaled
  or reversed.
- |Feature| ERT and IP lines: negative values, bad electrodes, spikes against the neighbours, reciprocals, repeats,
  errors, places of the electrodes, and the sign, shift and spikes of the polarization. See
  :ref:`guide-processing-lines`.
- |Feature| IP decay curves: the ``.bin`` file of a Syscal gives the whole curve of each measurement, and a table can too. Reject
  irregular curves (``decay_shape``), choose the windows of the chargeability (``decay_window``), and look at them
  (``decays``, ``decay_windows``). See :ref:`guide-processing-decays`.
- |Feature| SIP and SSIP: frequencies to remove, power lines, spikes, noise, the coupling between the cables, a wrong
  sign, a shift, smoothing, errors, bad repeats and weak shots.
- |Feature| :class:`~watex.DataStatistics`: the quality of the data, with a score and advice, suspicious readings, bad
  electrodes, repeats and reciprocals, coverage, the instrument, the variogram, correlations and principal components.
  See :ref:`guide-statistics`.
- |New| ``keep_repeats=True`` of :func:`~watex.read_erp`: several readings at one station, to join them with
  :class:`~watex.DataProcessor`.

.. rubric:: Inversion

- |Feature| :class:`~watex.SectionSettings`, for the ``settings`` of :class:`~watex.ERT`, :class:`~watex.IP`,
  :class:`~watex.SIP` and :class:`~watex.SSIP`: width and rows of the blocks, rows under a hill, limits of the
  resistivity, smoothing, and an RMS to stop at. A file keeps them for other lines. See :ref:`guide-ert-blocks`.
- |Feature| :class:`~watex.KnownZone`: a part of the ground whose resistivity is known, from a borehole for instance.
  ``borders`` are lines where the ground can change suddenly.
- |New| :meth:`ERT.plot_blocks <watex.ERT.plot_blocks>`, before or after the inversion,
  :meth:`ERT.plot_errors <watex.ERT.plot_errors>`, :meth:`ERT.plot_progress <watex.ERT.plot_progress>`, and
  ``plot("step_2")`` for the section after an iteration.
- |New| The options ``section_fill``, ``section_dots``, ``section_whole`` and ``section_veil`` of
  :func:`~watex.set_options`: blocks, small white points, all the blocks, and pale colors where the data see little.
- |Enhancement| With a topography, a section has its distances on the ground only. The option ``section_distance="both"`` brings back
  the second axis under it.
- |New| The option ``section_ticks``, for small ticks between the elevations.
- |Feature| :func:`~watex.plot_lines`: the sections of several lines on one page, with the same colors and the same distances, and
  one, two or more in each row. The legend is under each section, or only once. See :ref:`guide-ert-lines`.
- |Feature| :meth:`ERT.refine <watex.ERT.refine>`, also for IP, SIP and SSIP: invert a line again with the depth of the rock in
  boreholes, or from soundings. It follows the topography, and the section shows the boreholes. See :ref:`guide-ert-rock-depth`.
- |Feature| IP, SIP and SSIP: smoothing, style and limits of the polarization alone (``ip_smoothing``, ``ip_style`` and
  ``ip_bounds`` of :class:`~watex.SectionSettings`), and a known ``polarization`` in :class:`~watex.KnownZone`. See
  :ref:`guide-ip-ore`.
- |Feature| :meth:`IP.ore_indicators <watex.IP.ore_indicators>`, also for SIP and SSIP: the polarization over that of the
  background, the metal factor, the volume of metal grains, and the kind of ground. ``plot("ore")`` draws the kinds. See
  :ref:`guide-ip-ore-kinds`.
- |New| ``plot("relaxation")`` of :class:`~watex.SIP` and :class:`~watex.SSIP`, and the column ``relaxation``: where the relaxation time
  is short or long, also when a narrow band does not give the time itself. See :ref:`guide-sip-short-long`.
- |Enhancement| :class:`~watex.IP` says when the strongest polarization is under a conductor, where its depth is not sure.

- |Feature| :class:`~watex.MADF`, the multifaceted anomaly detection framework of Liu et al. (2024): three detectors find the unusual
  parts of a line, such as a leak, and a smooth section shows their score. It lists the zones, predicts other lines from a clean one
  with :meth:`~watex.MADF.predict`, and compares itself with an excavation with :meth:`~watex.MADF.check`. All its sections follow the topography. The command is ``watex madf``. See
  :ref:`guide-madf`.

.. rubric:: Ground in 3D

- |Feature| :class:`~watex.IP3D`: the resistivity and the chargeability, or the phase, of several lines in one inversion. See
  :ref:`tutorial-ore`.
- |Feature| :meth:`TargetBodies.plan_holes <watex.TargetBodies.plan_holes>`: an inclined borehole that crosses each body from the
  side to which it goes down.
- |Enhancement| :class:`~watex.TargetBodies` gives the part of each body that the measurements reach (``measured``), and warns when
  a body is mostly a guess. The best place to drill leaves out such a body.
- |Fix| The drawing of a wide block or of its bodies is no longer cut at the left and at the right.
- |New| :meth:`GroundBlock.covered <watex.GroundBlock.covered>`: the cells that the measurements reach.
- |Feature| ``View3D(...).plot("site")``: the ground surface with its hills, the sections under it at their places,
  and the volume between the lines, in one figure that turns. See :ref:`guide-view3d`.
- |Feature| Parallel sections in :class:`~watex.View3D`: a true, automatic or chosen distance between them (``spacing``),
  their alignment (``align``), a maximum depth, with or without topography, and a box with coordinates and a scale bar.
- |New| ``fractures`` of :class:`~watex.View3D`: drawn on each section, and joined from one line to the next.

.. rubric:: Water quality

- |Feature| :class:`~watex.LabCheck`: finds negative contents, false zeros, values under the limit of a method, calculated columns, double measurements
  that disagree and laboratory batches that differ. See :ref:`guide-lab-table`.
- |Feature| :class:`~watex.FieldEstimator`: estimates a metal from the values of a probe after a first campaign, with an interval, or says
  that nothing can. See :ref:`guide-field-estimate`.
- |Enhancement| :class:`~watex.GroupComparison` warns about negative contents, and the messages about them name :class:`~watex.LabCheck`.
- |Feature| :class:`~watex.GroupComparison`: compares rivers, aquifers or seasons from a few samples, with values under the detection
  limit, many quantities and close stations. It says how many samples the next campaign needs. See :ref:`guide-small-groups`.
- |Feature| :class:`~watex.SeawaterMixing`: the share of sea water in estuaries and coastal aquifers, and which ions and metals do not
  come from it. See :ref:`guide-sea-mixing`.

.. rubric:: Water supply of villages

- |Feature| :class:`~watex.WaterPoints`: finds the doubles, the exchanged places, the impossible values and the old visits of a list
  of water points, in French or English. It gives the alerts on the water quality and the table of the villages. See :ref:`guide-water-points`.
- |Feature| :class:`~watex.HouseholdSurvey`: from the answers of families to the litres, the time and the service ladder of WHO and UNICEF for
  each village, with intervals, and the number of families to visit. See :ref:`guide-households`.
- |Feature| :class:`~watex.WaterTrend`: the loss of flow or the fall of the water level from repeated visits, for the forecast.
  See :ref:`guide-water-trend`.
- |New| ``decline_error`` and ``growth_error`` in the table of :class:`~watex.SupplyForecast`, and columns such as ``litres_error`` in that of
  :class:`~watex.PriorityIndex`: the error of each village.
- |New| :meth:`SupplyForecast.scenarios <watex.SupplyForecast.scenarios>`: a dry year, new boreholes, another growth or more water for each
  person, for the same possible futures. ``plot("scenarios")`` draws them.
- |New| :meth:`SupplyForecast.compare_with <watex.SupplyForecast.compare_with>`: the forecast against a later survey, with its scores.
- |New| ``reasons_`` of :class:`~watex.PriorityIndex`, the main problem and the possible ranks of each village, and two figures:
  ``plot(view="reasons")`` and ``plot(view="map")``. The log says when two columns tell the same problem.
- |Docs| :ref:`guide-supply-steps`: a tool for each step of a project on the water of villages, with links to WATER4ALL-Africa and
  ANTICIP-EAU-CI.

.. rubric:: SBC, the desktop application

- |Breaking| SBC 0.29: the code of SBC leaves this repository for a private one. SBC stays free for 30 days, then needs a
  :ref:`license key <app-license>`. Its programs, their updates and these pages stay public, but there is no Python package of SBC
  any more. WATex does not change: it stays free and open.
- |New| SBC 0.29: :ref:`SBC without installation <app-install-windows>`, for Windows, is a public file.
- |Feature| SBC 0.28: the :ref:`MADF <app-madf>` of a line, alone or under its resistivity, with its unusual zones in the tab
  *Interpretation* and in the Excel file.
- |New| SBC 0.27: soundings are drawn with taller decades of resistivity, and ``View > Shape of the soundings`` has the
  :ref:`other axes <app-curve-look>`. ``View > Resistivity of the profiles`` makes the resistivity of a profile logarithmic.
- |Feature| SBC 0.26: SBC :ref:`for Linux <app-install-linux>`, without Python: a package for Ubuntu, Debian and Mint, and a single
  file for the other systems, which updates itself.
- |Feature| SBC 0.25: SBC :ref:`tells when a new version is out <app-update>`, shows what changed, and installs it now or at the
  next start. ``Help > What is new`` has the list of the changes.
- |Feature| SBC 0.24: :ref:`bodies to drill <app-bodies>` in the 3D block, with a borehole for each one, and limits to choose for
  the kinds of ground.
- |Feature| SBC 0.23: **Invert in 3D** gives the chargeability too, when all the :ref:`lines <app-fence>` have IP.
- |New| SBC 0.22: the section *Short or long relaxation*, for SIP and SSIP, when the measurements can tell it.
- |Feature| SBC 0.21: the tab *Interpretation* names the ground of a :ref:`sounding <app-sounding>` and ranks all the anomalies
  of a :ref:`profile <app-profile>`, in the figure and in the Excel file too.
- |New| SBC 0.19: :ref:`grids of the soundings and colors of the axes <app-curve-look>`, and a smooth line with its color and
  style for the :ref:`profiles <app-profile>`. AB/2 is logarithmic from the start, and the depths of the layers never are.
- |Feature| SBC 0.18: the sections *Kinds of ground, for ore* and *Metal factor*, for IP, SIP and SSIP.
- |Feature| SBC 0.17: the settings of the polarization alone in the window of the :ref:`known zones <app-known-zones>`.
- |Feature| SBC 0.16: the button :ref:`Rock found in boreholes <app-rock>` in the window of the known zones.
- |Feature| SBC 0.15: the button **Compare** :ref:`makes a page of several lines <app-compare>`, with the arrangement, the order
  of the lines and the legend.
- |New| SBC 0.14: a section with hills :ref:`without the axis of distances below <app-line-look>`, and small ticks between the
  elevations.
- |Feature| SBC 0.13: :ref:`a window that draws the blocks <app-line-settings>` before the inversion, with the known zones,
  the borders and the limits. The blocks can be fast, usual or fine.
- |Feature| SBC 0.13: the :ref:`errors of the measurements <app-line-checks>` with a limit to choose, the RMS and the section
  after each iteration.
- |New| SBC 0.13: the :ref:`look of the sections <app-line-look>`, with blocks, white points and pale zones, and points
  for Surfer (``.dat``).
- |Feature| SBC 0.12: the figure *Surface, sections and volume* of the :ref:`lines in 3D <app-fence>`, and parallel sections at
  a chosen distance, with a ruler or a box.
- |Feature| SBC 0.11: a window to :ref:`process the data <app-processing>` with the steps and the
  :ref:`statistics <app-statistics>` of WATex, points chosen with the mouse, and undo and redo that stay in the project.

.. rubric:: Rivers

- |Feature| :class:`~watex.SedimentFlux`: the suspended matter that a river carries, flow times concentration, with
  the load of each year and month, its interval, and the part of the time that was measured.
- |Feature| :class:`~watex.GapFiller`: the missing values of a station, from the flow, the rain and
  other stations. It tests its methods on hidden periods, and marks each value as measured or estimated.
- |Feature| :class:`~watex.TurbidityCurve` and :class:`~watex.SedimentRating`: the concentration from the turbidity,
  or from the flow with one or two power laws.
- |New| ``SedimentRating(shift=)``: the second part of a rating curve can be bent, ``C = a (Q - Q0)^b``, and WATex finds two parts
  more surely. See :ref:`guide-rating-curve`.
- |Feature| :class:`~watex.ContaminantFlux`: the metals, PAHs and PCBs that the suspended matter carries, with the load
  of each year and month and its interval.
- |Feature| :class:`~watex.FluxBudget`: the part of each tributary in what the outlet carries, and what is stored or
  added between the stations, for the suspended matter or for one contaminant.
- |Feature| :class:`~watex.SedimentQuality`: these substances against two limits of toxicity, with their season and
  their trend over the years.
- |New| :func:`~watex.read_contaminants`: analyses with symbols or names, units and detection limits.
- |New| :func:`~watex.read_river`: the file of a station, with English or French names.
- |New| :func:`~watex.datasets.load_mara` and :func:`~watex.datasets.load_mara_samples`: two stations of the Mara River
  in Kenya, from public data.
- |New| Seven commands in the terminal: :ref:`watex turbidity <cli-turbidity>`, :ref:`watex rating <cli-rating>`,
  :ref:`watex gaps <cli-gaps>`, :ref:`watex flux <cli-flux>`, :ref:`watex sediment-quality <cli-sediment-quality>`,
  :ref:`watex contaminants <cli-contaminants>` and :ref:`watex budget <cli-budget>`.
- |Feature| :func:`~watex.set_plot_style`, and the same options in ``plot`` for the figures of the rivers: title, French
  texts, size, colors, words, legend, grid, frame, scale. See :ref:`guide-river-look`.
- |New| ``figure=`` in these options, to draw in the window of another program.

Changed
~~~~~~~

- |Enhancement| ``robust=True``, the default of :class:`~watex.ERT`, :class:`~watex.IP`, :class:`~watex.SIP`,
  :class:`~watex.SSIP` and :class:`~watex.ERT3D`, now keeps the measurements of a strong body, such as a clay. Before, it gave
  them too little weight, and the clay could reach the surface. On 24 simulated cases, the usual error of the section falls by
  16 percent. **Sections differ from those of 2.0**: little on a clean line, sometimes much on a noisy one.
- |Enhancement| The inversion of a line of 100 electrodes is about 1.5 times faster, with the same result.
- |Enhancement| The inversion of large lines is faster, with the same result. A SSIP line of 3,044 measurements takes 6 minutes instead
  of 15 on one core.
- |Enhancement| Lines and profiles keep the current, the voltage, the contact and the repeats that the instrument gives.
- |Enhancement| The blocks of :class:`~watex.ERT3D` are pale, and the maps of :class:`~watex.View3D` empty, more than
  4 electrode spacings from a line, where nothing was measured.
- |API Change| SBC 0.13 opens the projects of all the versions before it. An older SBC does not open a project of 0.13: give the
  same :ref:`version <app-versions>` to all the people who share a project.

Fixed
~~~~~

- |Fix| The inversion of a line could stop too early, after a step that it had to shorten. It now continues, so
  a difficult line can need more than the 10 iterations of the default: WATex says so, and ``max_iter=20`` gives them.
- |Fix| :class:`~watex.ERT3D` could stop far from the data on noisy field lines. It now begins again from a smoother
  ground, and keeps the best result.
- |Fix| A section over a valley is drawn down to its bottom. Its deepest part was cut.
- |Fix| :func:`~watex.read_syscal` reads the texts of Prosys II that stop after the current, and the files that Prosys
  made. It warns when a file is a sequence without measurements.

Documentation and tools
~~~~~~~~~~~~~~~~~~~~~~~

- |Docs| A thin banner tells the last release, and opens its part of this page. It stays closed once you close it.
- |Docs| The :ref:`examples <examples>` are cards with all the figures of each page. Move them inside the card, and click on one to open
  the page at this figure. A search box and buttons keep the examples of one family. The figures
  turn in a circle: the first one follows the last one.
- |Docs| Five new studies: :ref:`example-road-hole`, :ref:`example-two-boreholes`, :ref:`example-latrine`, :ref:`example-nitrate` and
  :ref:`example-reservoir`.
- |Docs| A landscape at the top of the home page: each step, from the measurement to the pump, lights its place, above and under
  the ground.
- |Docs| The tools of the home page follow a study in six cards, from the plan to the rivers.
- |Docs| Three new sections on the home page: four real places with a checked result, ten lines of code with their section, and who
  uses WATex since 2022.
- |Docs| :ref:`story`: how WATex began in the villages of Côte d'Ivoire, and came back there with version 2.0. The home page
  opens it in a box, one chapter at a time.
- |Docs| :ref:`publications`: the papers that made WATex, use it, cite it, or that its tutorials do again.
- |Docs| The visits of the site are counted with GoatCounter, without cookies.
- |Docs| Three more plots in the Methods Gallery of the home page: a bad line that is cleaned, a borehole for a body of ore, and the
  soil that a river carries.
- |Docs| A chapter on the :ref:`processing of the data <guide-processing>`, from the first look to the statistics, and a page on the
  :ref:`blocks and known zones <guide-ert-blocks>`.
- |Docs| A hydrology section in the user guide, :ref:`guide-rivers`, from the file to the report, and a tutorial with real
  data, :ref:`tutorial-mara`.
- |Docs| The section :ref:`SBC <app>` follows SBC 0.13: :ref:`a line with bad measurements <app-noisy-line>` from the file to the
  result, all the :ref:`steps <app-processing-steps>` and :ref:`statistics <app-statistics>` of the windows, and
  :ref:`what each version brought <app-versions>`.
- |Docs| :ref:`app-display`: which figure of SBC to choose, and how to make it clear.
- |Docs| The page for the users of :ref:`IPI2Win, IX1D and RES2DINV <app-other-software>` says where to find the options of
  RES2DINV.
- |Docs| SBC: new pages on :ref:`IP lines <app-ip>`, on :ref:`mineral exploration <app-ore>` from the lines to the tonnage and the
  borehole, and on the tab :ref:`Interpretation <app-interpretation>`. The other pages follow SBC 0.24.
- |Docs| Theory: :ref:`decay curves <theory-decay>`, :ref:`metal grains and ore <theory-ore>`, :ref:`short or long relaxation time
  <theory-short-long>`, :ref:`boreholes in the inversion <theory-known-ground>`, :ref:`inversion in 3D <theory-inversion-3d>`, and a new page
  on the :ref:`volume and tonnage of a body <theory-bodies>`.
- |Docs| The tutorial :ref:`tutorial-ore`: standard IP on nine lines with topography, from the cleaning of the data to the
  borehole, with simulated files.
- |Docs| The tutorial :ref:`tutorial-ip-water`: standard IP beside the resistivity, to leave out a clay before drilling for
  water, with simulated files.
- |Docs| The landfill of Chaling in 3D, from twelve field lines in two directions: :ref:`tutorial-chaling-volume`.
- |Docs| :ref:`tutorial-gravel-plan` compares the inversion in 3D with joined sections, for four distances between lines.
- |Docs| All the numbers and figures of the guide and of the tutorials were calculated again with the new inversion. In the
  landfill of :ref:`Chaling <tutorial-chaling>`, the first point to check stays at the same place.

.. _changelog-2-0-0:

2.0.0
-----

*23 December 2026*

Added
~~~~~

.. rubric:: Surveys

- |Feature| :class:`~watex.ResistivityProfiling`: the station to drill on a profile, with its
  power, magnitude, shape, type and ``sfi``.
- |Feature| :class:`~watex.VerticalSounding`: the layers under a sounding, each with its 95 percent
  interval, and the ohmic area.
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
- |Feature| Every array along a line is read, recognized by its electrodes and inverted: Wenner alpha,
  beta and gamma, Schlumberger, gradient, dipole-dipole, pole-dipole and pole-pole.
  ``arrays`` of :class:`~watex.ElectricalSurvey` gives their names. An electrode that is
  very far is taken as infinite, and half a Schlumberger sounding is read. See :ref:`arrays`.
- |New| :meth:`~watex.ERT.explore`, for ERT and IP: many sections that explain the same
  data, the interval of a zone and the chance of a value.
- |New| ``plot`` draws one view or any list of them, such as ``["measured", "section"]``, for ERT, IP,
  SIP and SSIP. ``stations`` writes names on the ground.
- |New| ``with_topography`` of :class:`~watex.ElectricalSurvey`,
  ``SpectralSurvey`` and ``SpreadSpectrumSurvey``: the same measurements on another
  ground, also with distances measured on the slope. Res2dinv files with such distances
  are read too.
- |Enhancement| :func:`~watex.read_gradient` says when the voltages do not fit the distance AB, which
  can draw a false low at the ends of all the lines.
- |Feature| :class:`~watex.ResistivityMap`: the conductive and the polarizable axes of a map of
  parallel lines, the chance of each one, and the places to check first.
- |New| ``constraints`` of :class:`~watex.ResistivityProfiling`: places where you cannot
  drill, with the reason.
- |New| Readers of field files: :func:`~watex.read_erp`, :func:`~watex.read_ves`,
  :func:`~watex.read_soundings`, :func:`~watex.read_ert`, :func:`~watex.read_sip`, :func:`~watex.read_srs`,
  :func:`~watex.read_sp`, :func:`~watex.read_pumping`, :func:`~watex.read_flow_tests` and
  :func:`~watex.read_water`. French files, with ``;`` and decimal commas, are read too.
- |New| ``watex.processing``: from the recordings of SSIP to resistances and phases.

.. rubric:: Boreholes and water

- |Feature| :class:`~watex.InflowDepth`: how deep to drill, from the inflows of older boreholes, with
  the dry ones counted down to their depth.
- |Feature| :class:`~watex.PumpingTest` and :class:`~watex.StepDrawdownTest`: the
  properties of the aquifer, the losses of the borehole and its yield for years.
- |New| :func:`~watex.specific_capacity`: the flow for each metre of drawdown, to compare boreholes.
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
- |Enhancement| The ranking keeps the names of the sites when they are the index of the table, as
  :func:`~watex.collect_features` writes them.
- |Feature| ``watex.uncertainty``: an interval around every prediction.
- |Feature| ``solver="pygimli"`` or ``"simpeg"`` in :class:`~watex.ERT`, :class:`~watex.IP`,
  :class:`~watex.SIP` and :class:`~watex.SSIP`: the voltages of another program, as an option.
  See :ref:`guide-solvers`.
- |Feature| :class:`~watex.Surrogate`: a fast copy of a slow simulator, which also finds the
  parameters that explain a measurement.
- |New| :func:`~watex.validate_spatially` and :class:`~watex.SpatialBlockKFold`: scores in
  areas that the model did not see. The areas are the same on every computer.
- |New| :func:`~watex.validate_boreholes`: the score of a model of the permeability in boreholes that
  it did not see.
- |New| :func:`~watex.collect_features`, :func:`~watex.flow_classes` and
  :func:`~watex.permeability_classes`: the table and the classes that a model needs.

.. rubric:: Tools

- |Feature| Every option is checked before a calculation starts, with a message that says what it
  accepts (:ref:`parameters`). ``ERT(robust="no")`` was taken for ``True``: it is refused now.
- |New| ``watex.compat.sklearn.validate_params``: the same checks for functions and for
  :ref:`new methods <new-method-rules>`.
- |Feature| ``verbose`` in every object with a ``fit``: a progress bar, each iteration,
  or the details. ``fit_history_`` keeps the steps. See :ref:`progress`.
- |New| :func:`~watex.api.current_tracker`: the same progress for your own methods.
- |New| :func:`~watex.api.listen`: each step of a calculation, for an application with
  windows, which can also stop it.
- |Feature| :ref:`The command watex <cli>`: 20 commands to run the methods in a terminal.
  ``watex example`` writes a file to try them, :ref:`watex collect <cli-collect>` joins the surveys of
  many sites, and :ref:`cli-campaign` goes from the field files to the order in which to drill.
- |Feature| :class:`~watex.SurveyPipeline` and :class:`~watex.SurveyFeatures`: from field
  files to a model.
- |Feature| Plug-ins: :func:`~watex.show_plugins`, :func:`~watex.register_plugin` and
  :func:`~watex.check_plugin`.
- |Feature| :func:`~watex.plot_map`: stations, lines and sites on a map, with a satellite
  image under them as an option. See :ref:`guide-maps`.
- |New| :func:`~watex.cite` and :func:`~watex.show_methods`: the publication and the
  assumptions of each method.
- |New| Six datasets in ``watex.datasets``: Gbalo, Tankesse, Boundiali, Semien, Bagoue and Hongliu.
- |New| the option ``section_colors`` of :func:`~watex.set_options`: the colors of the sections, for example
  ``"jet"`` or ``"jet_r"``.
- |New| the option ``ruler_gap`` of :func:`~watex.set_options`: the space between the line of distances
  and a section, in points. With 0, the line lies on the ground, as before.
- |Feature| :func:`~watex.read_syscal`: the ``.bin`` files of a Syscal Pro and the texts of Prosys. The
  readers of soundings, profiles, sections and maps open them too, and warn about the wrong readings.
- |New| :func:`~watex.read_ves` opens the ``.ws3`` files of WinSev, and :func:`~watex.read_waypoints` the
  points of a Garmin GPS, which can be a topography.
- |Feature| :func:`~watex.read_geosoft` opens the databases (``.gdb``) and the XYZ tables of Geosoft, and
  :func:`~watex.read_gradient` too. :func:`~watex.read_grid` opens the grids of Geosoft, Surfer and ArcGIS,
  and :func:`~watex.read_shapes` the polygons and the shapefiles.
- |Feature| :func:`~watex.make_grid` makes a :class:`~watex.MapGrid` from a map, with its area above a
  limit and the outline of a zone. :func:`~watex.export_map` and ``MapGrid.save`` write the files for
  Geosoft and ArcGIS.
- |Feature| :class:`~watex.ERT3D` inverts many close lines together, in three dimensions, with the
  topography. The block is drawn with an open corner, and SBC has the same inversion. See :ref:`guide-volume`.
- |Docs| The tutorial :ref:`tutorial-gravel`: 13 parallel lines, the block of the ground and the volume of the gravel.
- |Feature| :class:`~watex.View3D` puts the sections of several lines at their places in 3D, as a
  fence or as maps at some depths, with boreholes, faults and roads. The mouse turns the figure, and ``save``
  writes a picture or one web page that anyone can turn. SBC has the same view. See :ref:`guide-view3d`.
- |New| ``with_electrodes`` of :class:`~watex.ElectricalSurvey` puts the electrodes at their surveyed places.
- |Docs| The tutorial :ref:`tutorial-landslide`: four real lines on a slope, and the place where the water goes down.
- |Feature| :func:`~watex.make_block` joins lines that cross, soundings and the topography into a block of the
  ground in 3D, and compares the lines where they cross. :class:`~watex.TargetBodies` finds the rock, the
  water or the ore in it, with the volume, the tonnage and the place to drill. See :ref:`guide-block`.
- |New| :func:`~watex.earth_resistance`: the resistance of earth rods in layered ground, for one rod or
  several rods connected together.
- |Fix| :class:`~watex.VerticalSounding` and SBC recognize a Wenner sounding when every MN is one third of
  AB. Before, its points were shifted as if MN had been changed in a Schlumberger sounding.
- |New| :func:`~watex.read_map_links` lists the files that a ``.map`` of Geosoft or an ``.mxd`` of ArcMap shows.
- |Feature| :func:`~watex.read_gradient` and :func:`~watex.survey.gradient_factor`: maps of
  resistivity and chargeability measured with the rectangle gradient array.
- |New| :func:`~watex.read_profiles`: all the lines of a file, also from several villages.
  :func:`~watex.read_erp` takes one of them with ``line``, and :func:`~watex.read_soundings` reads
  many soundings in one long table.
- |New| :func:`~watex.read_boreholes`: the table of a drilling campaign, with coordinates in degrees,
  minutes and seconds, and depths such as ``66 - 75``.
- |New| ``surface=True`` of :func:`~watex.plot_map` fills the ground between the lines.
- |Enhancement| Tables with a title, with names on several lines, or with a line of units are read.
- |Enhancement| Longitudes and latitudes are converted to UTM without ``pyproj``.
- |New| :func:`~watex.set_options` and :func:`~watex.option_context`: the precision of the summaries
  and the level of ``verbose``, for a session or a few lines.

.. rubric:: SBC, the desktop application

- |Feature| :ref:`SBC <app>` inverts soundings, profiles, ERT, IP, SIP and SSIP in a window, with
  topography. No code is needed.
- |Feature| An installer for Windows, with the license and the list of the installed files.
- |Breaking| SBC 0.4 has its own license: 30 days free, then a :ref:`license key <app-license>` from
  the author. WATex stays free, under the BSD 3-Clause license.
- |Feature| SBC 0.6 opens the files of a Syscal (``.bin``), of Prosys, of WinSev and of a Garmin GPS. Several
  gradient lines make a map.
- |Feature| SBC 0.7 opens the databases of Geosoft as maps, and exports a map to Geosoft and ArcGIS.
- |Enhancement| The logo of SBC is at the left of the menus, and opens ``Help > About SBC``.
- |Feature| :ref:`Maps <app-map>` of parallel lines and of boreholes, and files with many profiles.
- |New| The live log of a calculation, and panels that fold.
- |New| ``View > Space under the distances`` moves the line of distances away from the sections.
- |New| The Excel files have a sheet with the settings and the versions, and the table of a line
  tells which blocks are in the figure.
- |Enhancement| SBC opens a sounding saved as ``.dat``, and a table with AB/2 beside the full MN.
- |Enhancement| A logo, a first picture with the steps of the start, and the tribute to Professor
  Sombo Boko Célestin in ``Help > About SBC``.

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
- |API Change| The shape and the type of an anomaly follow the drawings of the published method, so
  a perfect V is no longer a "U".
- |Enhancement| Soundings are drawn with a linear AB/2 axis, a logarithmic resistivity and
  a full grid.

Fixed
~~~~~

- |Fix| Soundings are really inverted, and each layer has a 95 percent interval.
  ``invertVES`` of 0.3 was only a sketch of the
  calculation.
- |Fix| :class:`~watex.MXS` keeps the measured permeabilities. ``makeyMXS(categorize_k=True)`` of 0.3
  replaced them with 0.
- |Fix| :func:`~watex.read_srs` reads a recording that was stopped during a repeat, and
  :class:`~watex.SSIP` turns the shots whose current was recorded with the opposite sign. A
  channel with an impossible sign is left out.
- |Fix| The northing of station 980 in :func:`~watex.datasets.load_tankesse` is 895887. The
  published value, 894887, was a typing error.
- |Fix| Lines 2 and 3 of :func:`~watex.datasets.load_gbalo` have the resistivities of the field sheets. The values of 0.3
  were ten times too high.

Removed
~~~~~~~

- |Breaking| The electromagnetic methods, ``EM``, ``EMAP`` and ``MT``. They continue in
  `pyCSAMT <https://github.com/earthai-tech/pycsamt>`__.

Documentation and tools
~~~~~~~~~~~~~~~~~~~~~~~

.. rubric:: The site

- |Docs| A shorter README, whose details are in the documentation, and a link to PyPI in the
  navigation bar.
- |Docs| A search box on the page of the :ref:`API <api>`, for names, methods and usual words such
  as VES.
- |Docs| The references of the guide and the tutorials open on a click, with a link to the paper.
- |Docs| A new site: user guide, theory, glossary, API, and :ref:`complete examples <examples>`.
- |Docs| The :ref:`user guide <user-guide>` has seven parts, with an outline whose chapters open, and
  a page on :ref:`how to read it <guide-overview>`. Each chapter has the equations, all the views and options, and a script for your own data.
- |Docs| A section :ref:`CLI <cli>` in the navigation, in four parts, with a page for each command: what
  it does, how to choose its options, its table and the same in Python.
- |Docs| A section :ref:`SBC <app>` for the desktop application, with a page for each of its components, a
  :ref:`complete study <app-study>` with its files, :ref:`app-report`, and a page for the users of
  :ref:`IPI2Win, IX1D and RES2DINV <app-other-software>`.
- |Docs| A guide for the :ref:`migration <migration>` of a script of 0.3.
- |Docs| A menu beside the logo opens the documentation of version 0.3.
- |Docs| A new home page, and a new README whose examples are tested.

- |Docs| :ref:`Tutorials <guide-tutorials>`, complete studies with real field data. The first one goes from
  the published field files of :ref:`Gbalo, in the Bagoue region <tutorial-bagoue>`, to the points to drill. The
  second one goes from the recordings of three SSIP lines at :ref:`Baohuashan <tutorial-ssip>` to a target for copper. The
  third one looks for the leak under :ref:`the landfill of Chaling <tutorial-chaling>`, and compares its proposal
  with the excavation. The fourth one goes from the logs of :ref:`the Hongliu mine <tutorial-mxs>` to the next
  sections to pump, with :class:`~watex.MXS`. The fifth one looks for fractures in three villages of :ref:`Agnibilékrou
  <tutorial-agnibilekrou>`, with maps of parallel lines, soundings and boreholes. The sixth one starts
  from simulated :ref:`files of a Syscal and of a GPS <tutorial-field-files>`.

.. rubric:: Pages that go further

- |Docs| Profiles and soundings: :ref:`guide-profiling-shapes`, :ref:`guide-profiling-line`,
  :ref:`guide-sounding-curves` and :ref:`guide-sounding-layers`.
- |Docs| Sections: :ref:`guide-ert-field`, :ref:`guide-ert-settings`, :ref:`guide-ip-field`,
  :ref:`guide-ip-clay`, :ref:`guide-sip-frequencies` and :ref:`guide-ssip-cables`.
- |Docs| Self-potential, limits of a survey and rocks: :ref:`guide-sp-field`,
  :ref:`guide-sp-resistivity`, :ref:`guide-survey-limits` and :ref:`guide-petrophysics-section`.
- |Docs| Boreholes and water: :ref:`guide-pumping-limits`, :ref:`guide-pumping-steps`,
  :ref:`guide-between-boreholes-plan`, :ref:`guide-monitoring-plan` and :ref:`guide-water-file`.
- |Docs| Prediction: :ref:`guide-learning-surveys`, :ref:`guide-learning-tuning`,
  :ref:`guide-uncertainty-limits`, :ref:`guide-exploration-budget` and
  :ref:`guide-pipeline-campaign`.
- |Docs| :ref:`The other solvers <guide-solvers>`, :ref:`their precision <guide-solvers-precision>`, and
  :ref:`figures-for-a-report`.
- |Docs| Five studies: :ref:`example-campaign`, :ref:`example-errors`, :ref:`example-leak`,
  :ref:`example-volume` and :ref:`example-salt`.

.. rubric:: Tests and package

- |Tests| Every example of the documentation is run as a test, and its output compared.
- |Tests| Each change is tested on Linux and Windows, with the oldest and the newest
  versions of the libraries.
- |Build| The package is described in ``pyproject.toml`` only.
- |Build| A pushed tag sends the package to TestPyPI, then to PyPI: see
  :ref:`release`. The coverage of the tests is on Codecov.
- |Build| Read the Docs builds this site from ``.readthedocs.yaml``.
