.. _cli-example:

watex example: files to try
===========================

.. rst-class:: wx-app-lead

Write a file to try the commands, before you have your own.

First run
---------

.. code-block:: console

   $ watex example gbalo line.csv --line 1
   Written: line.csv
   $ watex example gbalo sounding.csv --sounding SE2
   Written: sounding.csv

The end of the name, ``.csv`` or ``.xlsx``, gives the kind of file.

Files from the field
--------------------

.. list-table::
   :header-rows: 1
   :widths: 26 50 24

   * - Name
     - What it holds
     - Command
   * - ``gbalo``
     - Profiles, with ``--line 1`` to ``3``, or one sounding with ``--sounding``
     - :ref:`watex erp <cli-erp>`, :ref:`watex ves <cli-ves>`
   * - ``tankesse``
     - Profiles, with ``--line``
     - :ref:`watex erp <cli-erp>`
   * - ``boundiali``, ``semien``
     - One sounding, with ``--sounding``
     - :ref:`watex ves <cli-ves>`
   * - ``bagoue``
     - 431 boreholes with their parameters. ``--part`` gives two files, to rank places.
     - :ref:`watex rank <cli-rank>`
   * - ``mara``
     - Flow and turbidity of a river, each hour. ``--station Emarti`` gives the station upstream.
     - :ref:`watex flux <cli-flux>`
   * - ``mara-samples``
     - 44 samples of this river, weighed in a laboratory
     - :ref:`watex turbidity <cli-turbidity>`
   * - ``hongliu``
     - Logs of boreholes, for the :ref:`permeability <guide-permeability>` in Python
     - none

Simulated files
---------------

WATex computes these files from a ground that is known, so you can compare the result with the
truth. The page of each command describes its ground.

.. list-table::
   :header-rows: 1
   :widths: 26 50 24

   * - Name
     - What it holds
     - Command
   * - ``ert``
     - Two conductors under a line
     - :ref:`watex ert <cli-ert>`
   * - ``timelapse``
     - The same line on three dates: ``--date March``, ``May`` or ``July``
     - :ref:`watex timelapse <cli-timelapse>`
   * - ``ip``
     - Clay and salt water
     - :ref:`watex ip <cli-ip>`
   * - ``sip``
     - Two zones, at four frequencies
     - :ref:`watex sip <cli-sip>`
   * - ``sp``
     - One source under a profile
     - :ref:`watex sp <cli-sp>`
   * - ``sp-section``
     - Water that leaves and arrives, in the ground of ``ert``
     - :ref:`watex sp-section <cli-sp-section>`
   * - ``erp-map``
     - Eleven lines over a fracture zone and a pocket of clay
     - :ref:`watex erp-map <cli-erp-map>`
   * - ``inflows``
     - Fourteen invented boreholes
     - :ref:`watex inflows <cli-inflows>`
   * - ``pumping``
     - A test of 12 hours
     - :ref:`watex pumping <cli-pumping>`
   * - ``step-test``
     - Four steps
     - :ref:`watex step-test <cli-step-test>`
   * - ``hydraulic-section``
     - Tests between three boreholes (``--part tests``) and their line (``--part line``)
     - :ref:`watex hydraulic-section <cli-hydraulic-section>`
   * - ``river``
     - Flow, rain and concentration of three years, with three gaps
     - :ref:`watex gaps <cli-gaps>`, :ref:`watex flux <cli-flux>`
   * - ``contaminants``
     - Metals and PCBs of 31 traps left in this river
     - :ref:`watex sediment-quality <cli-sediment-quality>`, :ref:`watex contaminants <cli-contaminants>`
   * - ``basin``
     - A folder with three tributaries, their outlet, and the lead of their particles
     - :ref:`watex budget <cli-budget>`
   * - ``plant``
     - A folder with the records of a treatment plant, its jar tests and its hand samples
     - :ref:`guide-jar-tests`, :ref:`guide-plant-sensors`, :ref:`guide-dose-advice`, :ref:`guide-plant-operation`, :ref:`guide-flood-forecast`
   * - ``mine-water``
     - A folder with the samples of the water of a mine, its flow, its treated batches and the costs of the service
     - :ref:`guide-mine-water`
   * - ``station``
     - A folder with the records of a station, its visits, pollutions, samples and parts, and a river with three stations
     - :ref:`guide-water-stations`
   * - ``campaign``
     - A folder with the surveys of four villages, and real boreholes
     - :ref:`cli-campaign`
   * - ``water``
     - Four invented samples
     - :ref:`watex water <cli-water>`

A command for each file
-----------------------

Each simulated file works at once with the command of the same name:

.. code-block:: bash

   watex example ip line.csv
   watex ip line.csv --figure line.png

Open the file in a spreadsheet, and replace its values with yours: this is the fastest way to a file that is read without
any ``--columns``.

Compare with the truth
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 44 36

   * - File
     - Truth
     - What the command finds
   * - ``sp``
     - Source at 90 m, 15 m deep
     - 90.6 m and 15.0 m
   * - ``sp-section``
     - Water leaves at 48 m and arrives at 107 m, 8 m deep
     - 49.5 m and 105.9 m, but 18 m deep
   * - ``pumping``
     - Transmissivity of 0.0004 m²/s
     - 0.000401 m²/s
   * - ``sip``
     - Relaxation times of 1 s and 0.03 s
     - See :ref:`watex sip <cli-sip>`

A method that finds a simulated ground is not proven on yours, but one that misses it must not be trusted there.

Options
-------

.. cli-options:: example

.. seealso::

   In Python, ``wx.datasets`` holds the files from the field, and :ref:`guide-survey-design` simulates a
   ground of your choice.
