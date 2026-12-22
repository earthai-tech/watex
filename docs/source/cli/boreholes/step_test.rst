.. _cli-step-test:

watex step-test: losses of a borehole
=====================================

.. rst-class:: wx-app-lead

Separate the losses of a borehole from those of the aquifer, from a test with several flows.

First run
---------

.. code-block:: console

   $ watex example step-test steps.csv
   Written: steps.csv
   $ watex step-test steps.csv --static-level 11.8 --figure steps.png --table steps_result.csv
   Step-drawdown test
     aquifer_loss  1687 s/m2
     well_loss     8.019e+05 s2/m5
     misfit        0.04514 m
     (note: Column 'level' was read as 'water_level'. The drawdown is the water
      level less the static level of 11.8 m.)
   Written: steps_result.csv
   Written: steps.png

The example is **simulated**: four steps, from 2 to 8 m³/h, with the depth of the water at the end of
each one.

.. figure:: /images/cli/step_test_steps.png
   :alt: Drawdown at each flow, with the part of the aquifer and that of the borehole.
   :align: center
   :width: 100%

   Drawdown at each flow, and its two parts.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``aquifer_loss``
     - Drawdown that comes from the aquifer. It grows with the flow.
   * - ``well_loss``
     - Drawdown that comes from the borehole. It grows with the square of the flow, so it matters most at high flows.
   * - ``misfit``
     - Distance between the test and the two losses (m)

What the command does
---------------------

1. It takes the drawdown at the end of each step.
2. It finds the two numbers *B* and *C* of the equation of Jacob, *s = B Q + C Q²*. *B* is the ``aquifer_loss`` and *C* the
   ``well_loss``.
3. If *C* would be negative, it is set to zero, and a note says so.

The file
--------

One row for each step: the ``flow`` (m³/h) and the ``drawdown`` (m), or the depth of the water with
``--static-level``. Three steps or more are needed to judge the result, and each step must have the
same duration.

Efficiency of the borehole
--------------------------

The efficiency is the part of the drawdown that comes from the aquifer: *B Q / (B Q + C Q²)*. With the result above:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Flow
     - Aquifer
     - Borehole
     - Efficiency
   * - 2 m³/h
     - 0.94 m
     - 0.25 m
     - 79%
   * - 4 m³/h
     - 1.88 m
     - 0.99 m
     - 65%
   * - 6 m³/h
     - 2.81 m
     - 2.23 m
     - 56%
   * - 8 m³/h
     - 3.75 m
     - 3.96 m
     - 49%

At 8 m³/h, half of the drawdown is lost in the borehole. A smaller flow for a longer time gives the same water with
less energy.

Follow a borehole over the years
--------------------------------

Do the same test every few years, and keep both tables. A ``well_loss`` that grows means that the screen or the gravel is
closing. An ``aquifer_loss`` that grows means that the aquifer gives less:

.. code-block:: bash

   watex step-test 2024.csv --static-level 11.8 --table result_2024.csv
   watex step-test 2026.csv --static-level 12.1 --table result_2026.csv

Give the static level of each day, not that of the first test.

Options
-------

.. cli-options:: step-test

The same in Python
------------------

.. code-block:: python

   import watex as wx

   steps = wx.StepDrawdownTest()
   steps.fit("steps.csv", static_level=11.8)
   print(steps.summary())
   steps.efficiency(6)   # at 6 m³/h
   steps.plot()

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The table gives the depth of the water``
     - Add ``--static-level``, the depth before the first step.
   * - ``no well loss was found``
     - The borehole may have cleaned itself during the test. Do the test again.

.. seealso::

   :ref:`guide-pumping-steps` explains the test, and the efficiency of a borehole at each flow.
   :ref:`watex pumping <cli-pumping>` finds the properties of the aquifer.
