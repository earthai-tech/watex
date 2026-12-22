.. _cli-hydraulic-section:

watex hydraulic-section
=======================

.. rst-class:: wx-app-lead

Find how easily water moves between the boreholes of a line, from pumping tests and an electrical
section.

First run
---------

.. code-block:: console

   $ watex example hydraulic-section tests.csv --part tests
   Written: tests.csv
   $ watex example hydraulic-section line.csv --part line
   Written: line.csv
   $ watex hydraulic-section tests.csv --ert line.csv --figure water.png --table water.csv
   ERT of line.csv: misfit 2.91 %
   Hydraulic conductivity section
     mean_conductivity  4.207e-05 m/s
     exponent           4
     misfit             5.008 %
     n_data             75
     (note: The water table is at the ground surface. If not, give its depth with
      --water-table. The exponent of the law is at its limit of 4: the electrical
      section shows less contrast than the ground, or not the same layers. The
      values are uncertain, and the section can even be upside down. Compare with
      the drill cuttings.)
   Written: water.csv
   Written: water.png

The example is **simulated**: three boreholes at 17.5, 30 and 42.5 m, with five depths in each one. A
layer of sand between 3 and 9 m stops at 30 m, where clay replaces it.

.. figure:: /images/cli/hydraulic_section_water.png
   :alt: Section between three boreholes, with a permeable layer on the left only.
   :align: center
   :width: 100%

   The sand is found on the left, and stops at the middle borehole. The squares are the tested depths.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``mean_conductivity``
     - Mean hydraulic conductivity between the boreholes (m/s)
   * - ``exponent``
     - How the conductivity of the water follows the electrical section. Close to 0, the section does not help.
   * - ``misfit``
     - Difference between the measured and the calculated drawdowns

Read the note too. Here it says that the exponent is at its limit, so the shape of the sand is right but
its values are uncertain.

The files
---------

One row for each place where the drawdown was measured, once it was steady:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Column
     - Meaning
   * - ``pump_x``, ``pump_depth``
     - Middle of the pumped interval (m)
   * - ``x``, ``depth``
     - Middle of the interval where the drawdown is measured (m)
   * - ``flow``
     - Flow of the pump, in the unit of ``--flow-unit``
   * - ``drawdown``
     - Drawdown (m)

The line has the form of :ref:`cli-ert`. With clay or salt water, use a polarization line and ``--ip`` in
place of ``--ert``, because the resistivity alone cannot tell them from each other:

.. code-block:: bash

   watex hydraulic-section tests.csv --ip line.dat --water-table 2.5 --figure water.png

Options
-------

.. cli-options:: hydraulic-section

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The water table is at the ground surface``
     - Give its depth with ``--water-table``.
   * - ``The exponent of the law is at its limit``
     - The electrical section is too shallow or too smooth. Compare the result with the drill cuttings, because it can be upside down.

.. seealso::

   :ref:`guide-between-boreholes` explains the method, and :ref:`guide-between-boreholes-plan` how to plan
   the tests.
