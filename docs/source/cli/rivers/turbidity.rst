.. _cli-turbidity:

watex turbidity: concentration from a sensor
============================================

.. rst-class:: wx-app-lead

Turn the turbidity of a sensor into a concentration of suspended matter, with a few samples weighed in a laboratory.

First run
---------

.. code-block:: console

   $ watex example mara-samples samples.csv
   Written: samples.csv
   $ watex turbidity samples.csv --figure curve.png
   Turbidity curve
     method        linear
     factor        0.9569
     power         1
     r2            0.9603
     error_factor  1.312
     (note: Error on samples that the curve has not seen: x1.32 for a straight
      line, x1.32 for a power. The straight line is used.)
   Written: curve.png

The 44 samples come from two stations of the Mara River, in Kenya.

.. figure:: /images/cli/turbidity_curve.png
   :alt: Concentration of the samples against their turbidity, with the curve.
   :align: center
   :width: 85%

   Each point is a sample. The line is the curve that the sensor will use.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``method``
     - ``linear`` for ``C = a T``, or ``power`` for ``C = a T^b``
   * - ``factor``, ``power``
     - ``a`` and ``b``, with the concentration in mg/L
   * - ``r2``
     - Part of the variations that the curve explains, up to 1
   * - ``error_factor``
     - Usual error: 1.31 means 31% too high or too low

The file of the samples
-----------------------

One row for each sample, with a column ``turbidity`` and a column ``concentration`` in mg/L. French names such as
``turbidité`` and ``MES`` are found too.

Series of a sensor
------------------

``--station`` applies the curve to the file of a station, and ``--table`` writes it with a new column
``concentration``:

.. code-block:: console

   $ watex example mara station.csv
   Written: station.csv
   $ watex turbidity samples.csv --station station.csv --table river.csv
   Turbidity curve
     method        linear
     factor        0.9569
     power         1
     r2            0.9603
     error_factor  1.312
     (note: Error on samples that the curve has not seen: x1.32 for a straight
      line, x1.32 for a power. The straight line is used.)
   Written: river.csv

``river.csv`` is ready for :ref:`watex gaps <cli-gaps>` and :ref:`watex flux <cli-flux>`. These commands can also do this step
themselves, with ``--samples samples.csv``.

Options
-------

.. cli-options:: turbidity

The same in Python
------------------

.. code-block:: python

   import watex as wx

   curve = wx.TurbidityCurve().fit("samples.csv")
   river = curve.transform("station.csv")
   curve.plot()

.. seealso::

   :ref:`guide-suspended-matter` explains when a curve must be made again.
