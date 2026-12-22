.. _cli-pumping:

watex pumping: pumping test
===========================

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

What the command does
---------------------

1. It turns the depth of the water into a drawdown, with ``--static-level``.
2. It looks for the transmissivity, and the storativity when it can, whose curve of Theis follows the readings.
3. It finds their 95% interval.
4. It checks the end of the test. If the drawdown grows faster than the curve, the aquifer has a limit.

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

Three methods
-------------

.. list-table::
   :header-rows: 1
   :widths: 24 36 40

   * - ``--method``
     - What it uses
     - When
   * - ``theis``
     - The whole curve
     - The default
   * - ``cooper_jacob``
     - A line through the late points
     - To compare with a calculation by hand
   * - ``recovery``
     - The level after the pump stops
     - When the flow changed during the pumping, because the recovery does not feel it as much

.. code-block:: console

   $ watex pumping test.csv --pumping-rate 6 --static-level 11.8 --method cooper_jacob --figure line.png
   Pumping test
     transmissivity  0.0004013 m2/s
     storativity     nan
     misfit          0.006136 m
     (method: cooper_jacob)
     (transmissivity 95% interval: 0.0004 to 0.0004)
     (note: Column 'level' was read as 'water_level'. The drawdown is the water
      level less the static level of 11.8 m. The water was measured in the pumped
      borehole, which cannot give the storativity.)
     (assumes: confined, uniform aquifer without limits)
   Written: line.png

.. figure:: /images/cli/pumping_line.png
   :alt: Drawdown against the logarithm of time, with a straight line.
   :align: center
   :width: 100%

   The method of Cooper and Jacob: the slope of the line gives the transmissivity.

First minutes of the test
-------------------------

At the start, the pump empties the borehole itself, and the readings say nothing about the aquifer. ``--start`` leaves them
out:

.. code-block:: console

   $ watex pumping test.csv --pumping-rate 6 --static-level 11.8 --start 30
   Pumping test
     transmissivity  0.0004011 m2/s
     storativity     nan
     misfit          0.004453 m
     (method: theis)
     (transmissivity 95% interval: 0.00039 to 0.00041)
     (note: Column 'level' was read as 'water_level'. The drawdown is the water
      level less the static level of 11.8 m. The water was measured in the pumped
      borehole, which cannot give the storativity.)
     (assumes: confined, uniform aquifer without limits)

Here the transmissivity stays the same, so the first minutes were good. If it changes a lot, keep the result with
``--start``.

Flow and duration
-----------------

The same borehole gives less when you ask for more years:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``--years``
     - Flow for a drawdown of 8 m
   * - 1
     - 6.31 m³/h
   * - 10
     - 5.74 m³/h
   * - 30
     - 5.50 m³/h

The flow falls slowly, because the drawdown follows the logarithm of time. ``--available-drawdown`` matters much more: count
it from the static level of the **dry season** down to a few metres above the pump.

Units
-----

The transmissivity is always in m²/s. ``--flow-unit`` and ``--time-unit`` say what you give, and the flows come back in the same
unit. These two commands are the same test:

.. code-block:: bash

   watex pumping test.csv --static-level 11.8 --pumping-rate 6
   watex pumping test.csv --static-level 11.8 --pumping-rate 100 --flow-unit L/min

Options
-------

.. cli-options:: pumping

The same in Python
------------------

.. code-block:: python

   import watex as wx

   test = wx.PumpingTest(method="theis")
   test.fit("test.csv", pumping_rate=6, static_level=11.8)
   print(test.summary())
   test.transmissivity_
   test.long_term_yield(available_drawdown=8, years=10)
   test.plot()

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
   * - ``cannot give the storativity``
     - Measure the water in a second borehole, and give its distance with ``--radius``.

.. seealso::

   :ref:`guide-pumping` explains the methods. The losses of the borehole itself need a step test:
   :ref:`watex step-test <cli-step-test>`.
