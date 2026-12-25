.. _cli-rating:

watex rating: concentration from the flow
=========================================

.. rst-class:: wx-app-lead

Find the power of the flow that gives the concentration, for a river without a turbidity sensor.

First run
---------

.. code-block:: console

   $ watex example mara station.csv
   Written: station.csv
   $ watex example mara-samples samples.csv
   Written: samples.csv
   $ watex rating station.csv --samples samples.csv --figure rating.png
   Turbidity curve of samples.csv: C = 0.957 T^1, usual error x1.31
   Sediment rating curve
     factor        144.4
     power         0.5136
     r2            0.1186
     error_factor  2.169
     (note: The flow explains only 12 percent of the variations of the
      concentration. Other data, such as the rain or another station, can help:
      see watex gaps.)
   Written: rating.png

``--samples`` first turns the turbidity of the station into a concentration, as :ref:`watex turbidity <cli-turbidity>` does.
Leave it out when your file already has a ``concentration``.

.. figure:: /images/cli/rating_rating.png
   :alt: Concentration against flow, with the rating curve.
   :align: center
   :width: 85%

   The same flow can carry very different concentrations in this river.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``factor``, ``power``
     - ``a`` and ``b`` in ``C = a Q^b``, with the flow in m³/s and the concentration in mg/L
   * - ``limit``
     - With two laws only: the flow where the second one starts
   * - ``shift``
     - With a bent law only: the flow ``Q0`` taken off before the power
   * - ``r2``
     - Part of the variations that the flow explains, up to 1
   * - ``error_factor``
     - Usual error: 2 means two times too high or too low

A low ``r2``, as here, means that the flow alone is a poor guide. :ref:`watex gaps <cli-gaps>` also uses the rain and
other stations.

One or two laws
---------------

Many rivers carry little at low water, and much more above some flow. ``--parts 2`` looks for this limit. By default,
WATex keeps two laws only if they fit clearly better. ``--shift`` bends the last one, as ``C = a (Q - Q0)^b``. See
:ref:`guide-rating-curve`.

Options
-------

.. cli-options:: rating

The same in Python
------------------

.. code-block:: python

   import watex as wx

   curve = wx.TurbidityCurve().fit("samples.csv")
   rating = wx.SedimentRating().fit(curve.transform("station.csv"))
   rating.predict([10, 100])

.. seealso::

   :ref:`guide-missing-river-data` compares this curve with the other methods.
