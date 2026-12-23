.. _cli-gaps:

watex gaps: missing values of a station
=======================================

.. rst-class:: wx-app-lead

Estimate the values that a station did not record, and say how far they can be wrong.

First run
---------

.. code-block:: console

   $ watex example river river.csv
   Written: river.csv
   $ watex gaps river.csv --table full.csv --figure full.png --start 2022-10-01 --end 2023-03-01
   Missing data
     method  trees
     filled  6.849 %
     (note: The methods were tested on 41 hidden periods of 25 days. Two power
      laws predict hidden periods better than one. The second one starts at 17.6
      m3/s. Usual error on hidden periods: x1.77 for 'season', x1.59 for
      'rating', x1.28 for 'trees'. 'trees' is used.)
   Written: full.csv
   Written: full.png

This river is **simulated**. Its file has the flow and the rain of three years, one value each day, but the
concentration is missing in three periods of 20 to 30 days.

.. figure:: /images/cli/gaps_full.png
   :alt: Measured and estimated concentrations during the winter of 2022.
   :align: center
   :width: 100%

   The estimated values have another color, with their 90% interval.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``method``
     - The method with the smallest error on periods that WATex hid from it
   * - ``filled``
     - Part of all the steps that were estimated

In the table, ``low`` and ``high`` hold the interval, and ``source`` says for each value if it is ``measured``,
``estimated``, ``season only`` or ``missing``.

The file
--------

One row for each date, with the columns that you have: ``flow``, ``turbidity``, ``concentration``, ``rain``. WATex uses
only those that were measured during the gaps. ``--target flow`` completes the flow in place of the concentration.

Test of the methods
-------------------

``--view methods`` draws the largest flood with the three methods. ``--view test`` compares the estimates of the hidden periods with their true values. Look at it before you use the
estimates:

.. code-block:: console

   $ watex gaps river.csv --view test --figure test.png
   Missing data
     method  trees
     filled  6.849 %
     (note: The methods were tested on 41 hidden periods of 25 days. Two power
      laws predict hidden periods better than one. The second one starts at 17.6
      m3/s. Usual error on hidden periods: x1.77 for 'season', x1.59 for
      'rating', x1.28 for 'trees'. 'trees' is used.)
   Written: test.png

.. figure:: /images/cli/gaps_test.png
   :alt: Estimated against measured concentrations in the hidden periods.
   :align: center
   :width: 85%

   Close to the line, the estimate is right.

Sensor and flow lost together
-----------------------------

In the Mara River, in Kenya, the flow stops when the turbidity stops. A station upstream is then the only help. Give it a
name with ``--stations``:

.. code-block:: console

   $ watex example mara station.csv
   Written: station.csv
   $ watex example mara upstream.csv --station Emarti
   Written: upstream.csv
   $ watex example mara-samples samples.csv
   Written: samples.csv
   $ watex gaps station.csv --samples samples.csv --max-gap 20D --stations Emarti=upstream.csv
   Turbidity curve of samples.csv: C = 0.957 T^1, usual error x1.31
   Missing data
     method  season
     filled  3.992 %
     (note: 181 value(s) of turbidity are above the highest sample (2544.22), so
      their concentration is less sure. The station 'Emarti' looks most like this
      one 16 h before (correlation 0.31). 'flow', 'turbidity' stopped in the gaps
      too, so they were not used. The methods were tested on 60 hidden periods of
      5.79 days. Usual error on hidden periods: x1.96 for 'season', x1.97 for
      'trees'. 'season' is used. 70 percent of the steps stay empty.)

WATex finds that the water needs 16 hours between the two stations. Here the second station does not beat the time of the
year, so WATex uses the ``season``, and the errors stay near a factor of 2. Such an estimate shows a usual value, not a flood.

``--max-gap 20D`` leaves the gaps of more than 20 days empty. Nothing can replace months without a sensor.

Options
-------

.. cli-options:: gaps

The same in Python
------------------

.. code-block:: python

   import watex as wx

   filler = wx.GapFiller().fit("river.csv")
   filler.data_.to_csv("full.csv", index=False)
   filler.plot("test")

.. seealso::

   :ref:`guide-missing-river-data` explains the methods, and tests them on rivers where the truth is known.
