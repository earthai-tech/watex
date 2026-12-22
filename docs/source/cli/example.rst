.. _cli-example:

watex example
=============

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
     - :ref:`cli-erp`, :ref:`cli-ves`
   * - ``tankesse``
     - Profiles, with ``--line``
     - :ref:`cli-erp`
   * - ``boundiali``, ``semien``
     - One sounding, with ``--sounding``
     - :ref:`cli-ves`
   * - ``bagoue``
     - 431 boreholes with their parameters. ``--part`` gives two files, to rank places.
     - :ref:`cli-rank`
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
     - :ref:`cli-ert`
   * - ``timelapse``
     - The same line on three dates: ``--date March``, ``May`` or ``July``
     - :ref:`cli-timelapse`
   * - ``ip``
     - Clay and salt water
     - :ref:`cli-ip`
   * - ``sip``
     - Two zones, at four frequencies
     - :ref:`cli-sip`
   * - ``sp``
     - One source under a profile
     - :ref:`cli-sp`
   * - ``sp-section``
     - Water that leaves and arrives, in the ground of ``ert``
     - :ref:`cli-sp-section`
   * - ``pumping``
     - A test of 12 hours
     - :ref:`cli-pumping`
   * - ``step-test``
     - Four steps
     - :ref:`cli-step-test`
   * - ``hydraulic-section``
     - Tests between three boreholes (``--part tests``) and their line (``--part line``)
     - :ref:`cli-hydraulic-section`
   * - ``campaign``
     - A folder with the surveys of four villages, and real boreholes
     - :ref:`cli-campaign`
   * - ``water``
     - Four invented samples
     - :ref:`cli-water`

Options
-------

.. cli-options:: example

.. seealso::

   In Python, ``wx.datasets`` holds the files from the field, and :ref:`guide-survey-design` simulates a
   ground of your choice.
