.. _cli-hydraulic-section:

watex hydraulic-section: ground between boreholes
=================================================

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
   ERT of line.csv: misfit 2.97 %
   Hydraulic conductivity section
     mean_conductivity  4.111e-05 m/s
     exponent           4
     misfit             4.963 %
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

What the command does
---------------------

1. It finds the electrical section of the line, from ``--ert`` or ``--ip``.
2. It supposes a law between this section and the hydraulic conductivity, and finds its ``exponent`` from the drawdowns.
3. It corrects the section where the drawdowns ask for it.
4. It compares all the tests with the result, for the ``misfit``.

The electrical section gives the shape of the layers, and the tests give the values.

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

The line has the form of :ref:`watex ert <cli-ert>`. With clay or salt water, use a polarization line and ``--ip`` in
place of ``--ert``, because the resistivity alone cannot tell them from each other:

.. code-block:: bash

   watex hydraulic-section tests.csv --ip line.dat --water-table 2.5 --figure water.png

Depth of the water
------------------

``--water-table`` is the depth of the water before pumping. The default is the ground surface, which is rare. Here the water is
at 1 m, and the second figure shows what the law alone gives:

.. code-block:: console

   $ watex hydraulic-section tests.csv --ert line.csv --water-table 1 --view law --figure law.png
   ERT of line.csv: misfit 2.97 %
   Hydraulic conductivity section
     mean_conductivity  4.297e-05 m/s
     exponent           4
     misfit             4.972 %
     n_data             75
     (note: The exponent of the law is at its limit of 4: the electrical section
      shows less contrast than the ground, or not the same layers. The values are
      uncertain, and the section can even be upside down. Compare with the drill
      cuttings.)
   Written: law.png

.. figure:: /images/cli/hydraulic_section_law.png
   :alt: Hydraulic conductivity from the electrical section alone.
   :align: center
   :width: 100%

   ``--view law``: the electrical section, turned into a conductivity. The first figure of this page also has the corrections that the tests ask for.

When the two views have the same layers, the electrical section helps. When they are very different, only the tests
speak, and the places between the boreholes are uncertain.

Tests that help the most
------------------------

- Pump in one interval, and measure in several others, in two boreholes or more.
- Use at least three depths, so that the layers can be separated.
- Wait until the levels are steady. A level that still falls gives a wrong conductivity.
- Note the depth of the middle of each interval, not that of its top.

The table of blocks
-------------------

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Column
     - Meaning
   * - ``x``, ``depth``, ``elevation``
     - Centre of the block (m)
   * - ``conductivity``
     - Hydraulic conductivity (m/s)
   * - ``law``
     - The same, from the electrical section alone
   * - ``coverage``
     - How well the tests see the block. It is 0 outside the boreholes.

Leave out the blocks with a coverage of 0 before you use the values.

Options
-------

.. cli-options:: hydraulic-section

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ert = wx.ERT().fit("line.csv")
   water = wx.HydraulicSection()
   water.fit("tests.csv", guide=ert, water_table=1)
   print(water.summary())
   water.plot()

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
