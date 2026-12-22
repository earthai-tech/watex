.. _cli-step-test:

watex step-test
===============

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

The file
--------

One row for each step: the ``flow`` (m³/h) and the ``drawdown`` (m), or the depth of the water with
``--static-level``. Three steps or more are needed to judge the result, and each step must have the
same duration.

Options
-------

.. cli-options:: step-test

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
   :ref:`cli-pumping` finds the properties of the aquifer.
