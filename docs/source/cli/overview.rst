.. _cli-all:

What each command does
======================

.. rst-class:: wx-app-lead

Run the methods of WATex in a terminal, without writing any Python. One line reads the file of
the field, does the calculation, and writes the table and the figure.

The command ``watex`` comes with the package, so :ref:`installation` is enough. Here it finds
where to drill on a line:

.. code-block:: console

   $ watex example gbalo line.csv --line 3
   Written: line.csv
   $ watex erp line.csv --constraints 360=road --figure line.png
   Electrical resistivity profiling
     station      320 m
     resistivity  93 ohm.m
     power        30 m
     magnitude    75 ohm.m
     shape        V
     type         NC
     sfi          1.073
     (note: Station 360 is more conductive, but it is within 30 m of a
      constraint.)
   Written: line.png

The first command writes a line of the field, Gbalo in Côte d'Ivoire, in a file. The second one
proposes to drill at 320 m, because the road at 360 m leaves no room at the best station.

First steps in the terminal
---------------------------

Read the overview first, then the page about files. The three others help when a study grows.

.. list-table::
   :header-rows: 1
   :widths: 60 40
   :class: wx-choose

   * - You want to
     - Read
   * - Write a command and understand its answer
     - :doc:`start/overview`
   * - Know what a file must look like
     - :doc:`start/files`
   * - Keep the results for a report, a spreadsheet or a map
     - :doc:`start/outputs`
   * - Do the same on a whole folder, or write a script
     - :doc:`start/many_files`
   * - Follow a study from the field files to the choice of a site
     - :doc:`start/campaign`

Commands for surveys
--------------------

These commands read what you measured at the surface. The first two need a profile or one point, the others a line of electrodes.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex erp <cli-erp>`
     - The best place to drill on a :ref:`resistivity profile <guide-profiling>`
   * - :ref:`watex erp-map <cli-erp-map>`
     - The conductive axes of a :ref:`map of parallel lines <guide-profiling-map>`, and the places to check
   * - :ref:`watex ves <cli-ves>`
     - The layers under a :ref:`vertical electrical sounding <guide-sounding>`
   * - :ref:`watex ert <cli-ert>`
     - The :ref:`section of the resistivity <guide-ert>` under a line
   * - :ref:`watex timelapse <cli-timelapse>`
     - What :ref:`changed under a line <guide-monitoring>` between two dates or more
   * - :ref:`watex madf <cli-madf>`
     - The :ref:`unusual parts of a line <guide-madf>`, such as a leak
   * - :ref:`watex ip <cli-ip>`
     - The :ref:`section of the polarization <guide-ip>`, to separate clay from water
   * - :ref:`watex target <cli-target>`
     - :ref:`Leachate or another target <guide-target>`, from the resistivity and the polarization together
   * - :ref:`watex water-content <cli-water-content>`
     - :ref:`Water content of a waste or a soil <guide-water-content>`, with a range
   * - :ref:`watex sip <cli-sip>`
     - The :ref:`phase at several frequencies <guide-sip>`
   * - :ref:`watex ssip <cli-ssip>`
     - The same, from :ref:`raw .SRS recordings <guide-ssip>`
   * - :ref:`watex sp <cli-sp>`
     - The sources of a :ref:`self-potential profile <guide-self-potential>`
   * - :ref:`watex sp-section <cli-sp-section>`
     - Where :ref:`water leaves and arrives <guide-sp-resistivity>` under this profile

Commands for boreholes and water
--------------------------------

These commands read what you measured in a borehole or in a laboratory, and compare the sites with each other.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex inflows <cli-inflows>`
     - :ref:`How deep to drill <guide-inflow-depth>`, from the inflows of older boreholes
   * - :ref:`watex pumping <cli-pumping>`
     - The properties of an aquifer, from a :ref:`pumping test <guide-pumping>`, and the flow
       that the borehole can keep for years
   * - :ref:`watex step-test <cli-step-test>`
     - The losses and the efficiency of a borehole, from a :ref:`step test
       <guide-pumping-steps>`
   * - :ref:`watex hydraulic-section <cli-hydraulic-section>`
     - How easily water moves :ref:`between the boreholes <guide-between-boreholes>` of a line
   * - :ref:`watex water <cli-water>`
     - The :ref:`quality of water samples <guide-water>`, and the treatments that they need
   * - :ref:`watex collect <cli-collect>`
     - One table with the surveys of many sites
   * - :ref:`watex rank <cli-rank>`
     - The :ref:`order in which to drill <guide-exploration>` the sites of a campaign

Commands for rivers
-------------------

These commands read the series of a station, and samples weighed in a laboratory.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex turbidity <cli-turbidity>`
     - The suspended matter from a :ref:`turbidity sensor <guide-suspended-matter>`
   * - :ref:`watex rating <cli-rating>`
     - The same from the flow, with one or two power laws
   * - :ref:`watex gaps <cli-gaps>`
     - The :ref:`missing values <guide-missing-river-data>` of a station
   * - :ref:`watex flux <cli-flux>`
     - The :ref:`tonnes that a river carries <guide-suspended-matter>`, by year or by month
   * - :ref:`watex sediment-quality <cli-sediment-quality>`
     - The metals, PAHs and PCBs above the :ref:`limits of toxicity <guide-river-contaminants>`
   * - :ref:`watex contaminants <cli-contaminants>`
     - The kilograms of each one that a river carries
   * - :ref:`watex budget <cli-budget>`
     - The :ref:`part of each tributary <guide-river-budget>`, and what is stored between the stations

Commands for treatment plants
-----------------------------

These commands read the book of a drinking water plant.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex jar-tests <cli-jar-tests>`
     - The :ref:`best dose <guide-jar-tests>` of coagulant in each jar test
   * - :ref:`watex plant-sensors <cli-plant-sensors>`
     - The :ref:`wrong values <guide-plant-sensors>` of the sensors
   * - :ref:`watex dose <cli-dose>`
     - The :ref:`dose of a new water <guide-dose-advice>`, with its range
   * - :ref:`watex flood-forecast <cli-flood-forecast>`
     - The :ref:`turbidity some hours ahead <guide-flood-forecast>`

Commands for the water of a mine
--------------------------------

These commands study a difficult water, such as the water that a mine pumps, before people or crops receive it.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex pit-inflow <cli-pit-inflow>`
     - The :ref:`water that enters a pit <guide-pit-inflow>`
   * - :ref:`watex water-source <cli-water-source>`
     - The :ref:`values to plan for <guide-water-source>`, from some samples
   * - :ref:`watex treatment-train <cli-treatment-train>`
     - The water after :ref:`several treatments <guide-treatment-train>`, or the ones to choose
   * - :ref:`watex batches <cli-batches>`
     - The :ref:`batches <guide-batch-release>` that can leave the plant
   * - :ref:`watex irrigation <cli-irrigation>`
     - The area, the salt and the metals of :ref:`an irrigation <guide-water-shares>`
   * - :ref:`watex service-cost <cli-service-cost>`
     - The :ref:`price of a cubic metre <guide-service-cost>`, and the chance of a loss

Commands for the stations that measure a water
----------------------------------------------

These commands read what a small station sends, and say when the water is not usual.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it finds
   * - :ref:`watex water-watch <cli-water-watch>`
     - The :ref:`alerts <guide-water-alerts>`, their texts, and how many are false
   * - :ref:`watex probe-correction <cli-probe-correction>`
     - The values of a :ref:`dirty probe <guide-probe-correction>`, corrected
   * - :ref:`watex station-network <cli-station-network>`
     - The :ref:`part of the river <guide-station-network>` where a pollution came in
   * - :ref:`watex station-power <cli-station-power>`
     - The :ref:`battery and the panel <guide-station-power>` that a station needs

Tools of the command line
-------------------------

These commands calculate nothing. They help to prepare a file and to learn the others.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Command
     - What it does
   * - :ref:`watex check <cli-check>`
     - Shows how WATex reads a file, before any calculation
   * - :ref:`watex convert <cli-convert>`
     - Writes an ERT or IP file for :ref:`another program <guide-exchange>`
   * - :ref:`watex example <cli-example>`
     - Writes a file from the field or a simulated one, to try the commands
   * - :ref:`watex methods <cli-methods>`
     - Lists the methods, also those of :ref:`other packages <guide-plugins>`
