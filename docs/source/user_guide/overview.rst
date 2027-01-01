.. _guide-overview:

How to read the guide
=====================

The guide has ten parts. Nine of them teach the methods, from the field to the choice of a site, and the last one has
:ref:`tutorials <guide-tutorials>` with real field data. In the list of the parts, the arrow of a chapter shows what it
holds.

The examples use the data that come with WATex, or a ground that is simulated on the page,
so you can run them as they are. They all follow the same pattern: create an object, call
``fit``, read the results that end with an underscore.

Two other sections complete the guide. The :ref:`scientific background <theory>` gives the reasoning behind each
method, and the :ref:`examples <guide-pictures>` show each method with a picture and join several of them in complete
studies.

Data processing and quality
---------------------------

The inversion is the last step. Before it, the data are checked, corrected and edited, and each change can be taken back.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Correct, edit and undo
     - Any data
     - :doc:`processing/steps`
   * - Prepare a sounding or a profile
     - VES or ERP
     - :doc:`processing/soundings_profiles`
   * - Prepare a section
     - ERT or IP
     - :doc:`processing/lines`
   * - Prepare several frequencies
     - SIP or SSIP
     - :doc:`processing/spectra`
   * - Know the quality of the data
     - Any data
     - :doc:`processing/statistics`

Electrical resistivity methods
------------------------------

A current goes into the ground between two electrodes, and two others measure a voltage. These methods use the same measurement and differ by the places of the electrodes. A profile finds the place along a line, a sounding finds the depth at one point, and a section gives both.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Find the best station along a line
     - A line with one length of AB
     - :doc:`resistivity/profiling`
   * - Find the depth and the resistivity of the layers
     - One point, AB longer and longer
     - :doc:`resistivity/sounding`
   * - See a section of the ground
     - A line of 16 electrodes or more
     - :doc:`resistivity/ert`
   * - See several sections together, turn them and cut them at a depth
     - Two lines or more, with their coordinates
     - :doc:`resistivity/view3d`
   * - Find a body in 3D, its volume and where to drill
     - Several lines that cross, or soundings
     - :doc:`resistivity/block`
   * - See the ground in 3D, from one inversion of all the lines
     - Parallel lines, at most 4 electrode spacings apart
     - :doc:`resistivity/volume`
   * - The same, with electrodes on a grid, in boreholes or under water, or with a file of RES3DINV
     - A grid of electrodes, or any places on the map
     - :doc:`resistivity/volume_sites`
   * - Follow what changes from one date to the next
     - The same line at two dates or more
     - :doc:`resistivity/monitoring`
   * - Find a leak, or another zone that differs from its surroundings
     - A line of 16 electrodes or more, and a clean line if possible
     - :doc:`resistivity/anomalies`

Polarization and self-potential methods
---------------------------------------

Resistivity alone cannot separate clay from water, because both conduct the current. The polarization reacts to the clay and to the size of the grains, and the self-potential to the movement of the water.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Separate clay from water
     - An ERT line with chargeability or phase
     - :doc:`polarization/ip`
   * - Learn about the size of the grains or pores
     - The same line at four frequencies or more
     - :doc:`polarization/sip`
   * - Use the recordings of a spread-spectrum instrument
     - ``.SRS`` files, or current and voltage
     - :doc:`polarization/ssip`
   * - Find where water leaves and arrives
     - A line of natural voltages
     - :doc:`polarization/self_potential`

Survey planning and rock physics
--------------------------------

A simulation says before the field work if a target can be seen. Rock physics says after it what the resistivity means: porosity, clay or water.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Choose the array and the spacing
     - An idea of the target
     - :doc:`planning/survey_design`
   * - Turn a resistivity into porosity or clay
     - Samples, or a law of your area
     - :doc:`planning/petrophysics`
   * - Replace a slow simulator by a fast one
     - A simulator written in Python
     - :doc:`planning/surrogate`
   * - Check a section with pyGIMLi or SimPEG
     - A line of measurements
     - :doc:`planning/solvers`

Boreholes for water and for ore
-------------------------------

A borehole says what the ground is really made of, at one place. Its tables are read once, checked, then used by the other methods.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Check the tables, draw a log, guide a section
     - Any boreholes
     - :doc:`boreholes/tables`
   * - Know if the screens are in front of the water
     - The construction and the inflows
     - :doc:`boreholes/water`
   * - Find the rich intervals and check the laboratory
     - Samples, directions and control samples
     - :doc:`boreholes/ore`
   * - Know where the good rock begins, for a quarry
     - Cored boreholes: recovery, RQD, strength, laboratory tests
     - :doc:`boreholes/quarry`

Hydrogeology and water quality
------------------------------

Geophysics chooses the place. After the drilling, a test tells how much water the borehole can give, and an analysis tells if people can drink it. With the population of the villages, WATex then says how long this water will be enough.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Know the aquifer and the flow for years
     - Levels during a pumping
     - :doc:`hydrogeology/pumping`
   * - See the permeable layers between boreholes
     - A section, and pumping tests in intervals
     - :doc:`hydrogeology/between_boreholes`
   * - Estimate K in layers without a test
     - Logs, and K in a part of the layers
     - :doc:`hydrogeology/permeability`
   * - Check an analysis and choose a treatment
     - The file of the laboratory
     - :doc:`hydrogeology/water_quality`
   * - Know which villages will lack water, and where to act first
     - Population and flow of each village
     - :doc:`hydrogeology/supply`
   * - Find the dose of coagulant that clears a water
     - Jar tests
     - :doc:`hydrogeology/jar_tests`
   * - Get a dose of coagulant for the water of today
     - Jar tests, turbidity, and other sensors if any
     - :doc:`hydrogeology/dose_advice`
   * - Turn a dose into product, pump and stock, and judge an advice
     - Doses, flow, alkalinity
     - :doc:`hydrogeology/plant_operation`
   * - See a flood of mud some hours before it comes
     - Turbidity, and rain upstream, each hour
     - :doc:`hydrogeology/flood_forecast`
   * - Know which values of the sensors of a plant are wrong
     - Their records, and samples measured by hand
     - :doc:`hydrogeology/plant_sensors`
   * - Use the water that a mine pumps, for people or for a field
     - Samples of two seasons, the pumped flow
     - :doc:`hydrogeology/mine_water`
   * - Know how much water enters a pit, and which wells fall
     - Size of the pit, conductivity, recharge
     - :doc:`hydrogeology/pit_inflow`
   * - Choose several treatments in a row, and release each batch
     - Analyses of the raw and of the treated water
     - :doc:`hydrogeology/treatment_train`
   * - Find the price of a cubic metre that covers the costs
     - Prices and costs, with their ranges
     - :doc:`hydrogeology/service_cost`
   * - Get an alert when a pollution passes in a river
     - Records of a station every hour or less
     - :doc:`hydrogeology/water_alerts`
   * - Correct a probe that got dirty
     - Its records, and the readings of each visit
     - :doc:`hydrogeology/probe_correction`
   * - Build a solar station that does not stop
     - Current of each part, sun of the worst month
     - :doc:`hydrogeology/station_power`

Hydrology: Rivers and suspended matter
--------------------------------------

A river carries soil, and what sticks to it. A sensor of turbidity and a few samples give the load of each year, also when the sensor stopped for some weeks.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - See what WATex can do for a river
     - A station, or only a question
     - :doc:`rivers/possibilities`
   * - Know the soil that a river carries
     - Flow and turbidity, and samples weighed in a laboratory
     - :doc:`rivers/suspended_matter`
   * - Complete the dates without a measurement
     - A series with gaps, and the flow, the rain or another station
     - :doc:`rivers/missing_data`
   * - Know if the particles are polluted, and what they carry
     - Analyses of metals, PAHs or PCBs, with the flow and the suspended matter
     - :doc:`rivers/contaminants`
   * - Find which tributary brings the most, and where matter is stored
     - A station at the outlet and one on each tributary
     - :doc:`rivers/budget`
   * - Write the report of a station
     - Its file, and the analyses of its particles
     - :doc:`rivers/report`
   * - Draw these figures in French, or with your own colors
     - Any result about rivers
     - :doc:`rivers/look`

Machine learning and choice of sites
------------------------------------

The boreholes that were drilled teach where to drill the next ones. These chapters train a model, test it in new areas, give the uncertainty of each prediction, and rank the sites.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Predict the flow or its class
     - A table of known boreholes
     - :doc:`prediction/learning`
   * - Give an interval and a chance
     - The same table
     - :doc:`prediction/uncertainty`
   * - Rank the sites to drill
     - Known boreholes, and surveys of new sites
     - :doc:`prediction/exploration`
   * - See the lines and sites on a satellite image
     - Their coordinates
     - :doc:`prediction/site_maps`

Pipelines and plug-ins
----------------------

A study with many lines needs the same treatment for each of them. A pipeline writes the treatment down, and a plug-in adds your own method to WATex.

.. list-table::
   :header-rows: 1
   :widths: 40 32 28
   :class: wx-choose

   * - You want to
     - You have
     - Read
   * - Treat many surveys in the same way
     - The files of the field
     - :doc:`automation/pipeline`
   * - Add your own method or correction
     - A Python function or class
     - :doc:`automation/plugins`

Tutorials
---------

A tutorial is a complete study, with real field data in all but the last four. It starts with the files and their errors, and ends with a decision. The chapters of the guide teach one method at a
time. Here the methods work together, and the data are not always kind.

.. list-table::
   :header-rows: 1
   :widths: 28 36 36
   :class: wx-choose

   * - Tutorial
     - Use it when
     - What you get
   * - :doc:`tutorials/bagoue/index`
     - You have resistivity profiles and soundings of a village, and boreholes of the region
     - Two points to drill or to measure again, their depth, and the chance of enough water
   * - :doc:`tutorials/ssip/index`
     - You have spread-spectrum recordings of long lines, and look for sulfides or clays
     - Polarized zones without the effect of the cables, and which of them the data prove
   * - :doc:`tutorials/chaling/index`
     - You have many resistivity lines over a landfill, and look for a leak
     - The place to check first, what the data prove, and a comparison with the excavation
   * - :doc:`tutorials/mxs/index`
     - You have logs of many boreholes, and few pumping tests
     - Classes of permeability with their risk, and the next sections to pump
   * - :doc:`tutorials/agnibilekrou/index`
     - You have maps of parallel lines with resistivity and chargeability, soundings, and boreholes of the region
     - The conductive axes that luck does not explain, the first place to drill, and its depth
   * - :doc:`tutorials/field_files/index`
     - You come back with the files of a Syscal, of WinSev and of a GPS
     - The station to drill and its coordinates, without the wrong readings; its files are simulated
   * - :doc:`tutorials/quarry/index`
     - You receive a database and a grid of Geosoft, and must give files for Geosoft or ArcGIS
     - The rock to open for a quarry, its cover and its area; its files are simulated
   * - :doc:`tutorials/pylon/index`
     - You have Wenner soundings, and must choose the earth rods of a pylon or a building
     - The length and the number of the rods, also for the dry season; its files are simulated
   * - :doc:`tutorials/crossing/index`
     - You have lines that cross each other, and soundings on their lows
     - The direction of the fractures, and the place where they cross; its files are simulated
   * - :doc:`tutorials/landslide/index`
     - You have several ERT lines on a slope, and want to see them together
     - Four sections in 3D, maps at some depths, and the place where the water goes down
   * - :doc:`tutorials/gravel/index`
     - You have, or plan, many parallel lines close to each other
     - One block of the ground in 3D, and the volume of the gravel in it; its files are simulated
   * - :doc:`tutorials/ip_water/index`
     - Your ERT line has a low resistivity, and you want to know if it is water or clay
     - The two compared with the IP, and the place to drill; its files are simulated
   * - :doc:`tutorials/ore/index`
     - You look for an ore body with IP, on one line or on several
     - The chargeability in 3D, the tonnage of the polarized rock, a false body, and an inclined borehole; its files are simulated
   * - :doc:`tutorials/mara/index`
     - You have the flow and the turbidity of a river, and want the tonnes that it carries
     - The load of two stations, the land that gives the soil, and a gap completed with its error
