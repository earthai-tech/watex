.. _cli-pumping:

watex pumping
=============

.. rst-class:: wx-app-lead

Find the properties of an aquifer from a pumping test, and the flow that the borehole can keep for
years.

First run
---------

.. code-block:: console

   $ watex example pumping test.csv
   Written: test.csv
   $ watex pumping test.csv --pumping-rate 6 --static-level 11.8 --figure test.png
   Pumping test
     transmissivity  0.0004013 m2/s
     storativity     nan
     misfit          0.006136 m
     (method: theis)
     (transmissivity 95% interval: 0.0004 to 0.0004)
     (note: Column 'level' was read as 'water_level'. The drawdown is the water
      level less the static level of 11.8 m. The water was measured in the pumped
      borehole, which cannot give the storativity.)
     (assumes: confined, uniform aquifer without limits)
   Written: test.png

The example is **simulated**: 12 hours at 6 m³/h, in a ground with a transmissivity of 0.0004 m²/s. The
file gives the depth of the water, so ``--static-level`` is its depth before the pump starts.

.. figure:: /images/cli/pumping_test.png
   :alt: Drawdown against time, with the curve of Theis.
   :align: center
   :width: 100%

   The drawdown, and the curve that explains it.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``transmissivity``
     - How easily the water moves to the borehole. The bracket gives its 95% interval.
   * - ``storativity``
     - Water that the ground releases. It needs a second borehole, with ``--radius``; otherwise it is ``nan``.
   * - ``misfit``
     - Distance between the test and the curve (m)

The file
--------

One row for each reading: the ``time`` (min) and the ``drawdown`` (m), or the depth of the water
with ``--static-level``. ``--time-unit`` and ``--flow-unit`` change the units.

Flow for the years to come
--------------------------

``--available-drawdown`` is how far you accept that the water goes down. WATex then gives the flow that
the borehole can keep for ``--years``:

.. code-block:: console

   $ watex pumping test.csv --pumping-rate 6 --static-level 11.8 --available-drawdown 8 --years 10
   Pumping test
     transmissivity  0.0004013 m2/s
     storativity     nan
     misfit          0.006136 m
     (method: theis)
     (transmissivity 95% interval: 0.0004 to 0.0004)
     (note: Column 'level' was read as 'water_level'. The drawdown is the water
      level less the static level of 11.8 m. The water was measured in the pumped
      borehole, which cannot give the storativity.)
     (assumes: confined, uniform aquifer without limits)
   Flow for 10 years: 5.74 m3/h

This flow supposes no rain on the aquifer, and a ground that stays the same far away. A test of a few
hours says little about ten years, so it is an estimate.

Recovery
--------

``--method recovery`` uses the water level after the pump stops, with the duration of the pumping:

.. code-block:: bash

   watex pumping recovery.csv --method recovery --pumping-rate 6 --pumping-time 720

``--method cooper_jacob`` fits a line to the late points. Prefer ``theis``, the default, which uses
the whole test.

Options
-------

.. cli-options:: pumping

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``The table gives the depth of the water``
     - Add ``--static-level``, the depth before the pump starts.
   * - The long-term yield is more than the flow of the test
     - Test the borehole at that flow first, because its losses grow with the flow.
   * - ``At the end, the drawdown grows faster``
     - The aquifer has a limit. See :ref:`guide-pumping-limits`.

.. seealso::

   :ref:`guide-pumping` explains the methods. The losses of the borehole itself need a step test:
   :ref:`cli-step-test`.
