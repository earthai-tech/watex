.. _guide-rating-curve:

Rating curve: Reading its two parts
===================================

A :term:`sediment rating curve` gives the suspended matter from the flow. On logarithmic axes, one power of the flow is one
straight line. Many rivers do not follow one line: the points rise slowly at low water, then much faster in the floods, and
the second part can be bent. Each of these shapes says something about the river, and changes the load of the year.

Three shapes
------------

One line, two lines, or two lines with the second one bent:

.. math::
   :label: eq-rating-parts

   C = \begin{cases}
   a_1\,Q^{b_1} & Q \le k \\
   a_2\,(Q - Q_0)^{b_2} & Q > k
   \end{cases}

with the concentration :math:`C` in mg/L and the flow :math:`Q` in m³/s. The two parts meet at the flow :math:`k`. With
:math:`Q_0 = 0` the second part is straight.

The file :download:`daily_river.csv <data/daily_river.csv>` holds an invented river, with one value each day for twelve
years. It was made with :math:`k = 240` and :math:`Q_0 = 150` m³/s:

.. code-block:: pycon

   >>> import watex as wx
   >>> rating = wx.SedimentRating().fit("daily_river.csv")
   >>> rating.power_.round(1).tolist()
   [1.0, 1.3]
   >>> round(rating.limit_, -1), round(rating.shift_, -1)
   (240.0, 150.0)

.. figure:: /images/user_guide/river_two_parts.png
   :alt: Suspended matter against flow, with a slow part below 238 m3/s and a fast, bent part above.
   :align: center
   :width: 85%

   ``rating.plot()``. The red dashed line is :math:`k`. The black points are the medians of each range of flow: look at them
   first, because they show the shape without any curve.

What each part means
--------------------

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - On the figure
     - Usual reading
     - Check it with
   * - Slow part, below ``limit_``
     - Low water carries fine matter that is always there, sometimes organic
     - The organic part of the samples
   * - Change of slope, ``limit_``
     - The flow where floods start to bring soil, or to lift the bed
     - The dates of the floods, the level of the banks
   * - Fast part, above ``limit_``
     - Rain washes the slopes, and the river takes its bed again
     - The rain, the land upstream
   * - Bend, ``shift_``
     - The matter rises quickly, then more slowly: the loose soil may run out
     - The start and the end of the same flood

This is a reading, not a proof: the curve sees only the flow. In large German rivers, a change of slope was found at 52 of 62
stations, and the slow part came mostly from organic matter made in the river [#hoffmann]_.

.. warning::

   Do not compare ``power_`` of a straight part with that of a bent one. With a shift, the slope on the figure is
   :math:`b_2\,Q / (Q - Q_0)`. It is steep near :math:`k` and comes down to :math:`b_2` in the large floods.

Why the shape matters
---------------------

Here 41 percent of the days are above the change of slope, and they carry 94 percent of the matter. The curve must be right
there. The same river with the three shapes:

.. code-block:: pycon

   >>> river = wx.read_river("daily_river.csv")
   >>> flow = river["flow"].to_numpy()
   >>> load = (flow * river["concentration"]).sum()
   >>> for options in ({"parts": 1}, {"shift": 0}, {"shift": "find"}):
   ...     curve = wx.SedimentRating(**options).fit(river)
   ...     found = (flow * curve.predict(flow)).sum() / load
   ...     print(options, round(found, 2))
   {'parts': 1} 0.85
   {'shift': 0} 1.08
   {'shift': 'find'} 1.01

One line loses 15 percent of the load, and two straight parts add 8 percent.

.. figure:: /images/user_guide/river_three_curves.png
   :alt: The three curves on the same points: one line, two straight parts, and a bent second part.
   :align: center
   :width: 80%

   The curves are close in the middle and separate in the floods, where the load is.

How WATex chooses
-----------------

By default, WATex adds a part or a shift only when it fits clearly better. The values of two close days are alike, so ten
years of data say less than their number: WATex counts only the independent values.

This was measured on simulated rivers of about eleven years, one value each day:

- With two parts, like the Rhône at Jons, WATex found both in 40 rivers out of 40.
- With one line, it wrongly found two parts in 1 river out of 200.
- A small shift, 41 m³/s for a change of slope at 606 m³/s, was never seen. The points are too scattered, and the curve
  almost does not change.

A short series hides the second part: with 200 or 800 days, WATex usually keeps one line. If you know that the river has
two parts, ask for them with ``parts=2``.

A published value can be imposed:

.. code-block:: pycon

   >>> known = wx.SedimentRating(parts=2, shift=40.7).fit(river)
   >>> known.shift_
   40.7

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 22 18 60

   * - Option
     - Default
     - When to change it
   * - ``parts``
     - ``"auto"``
     - ``1`` or ``2`` to impose the number of parts
   * - ``shift``
     - ``"auto"``
     - ``0`` for straight parts, ``"find"`` to look for the bend, or a flow in m³/s

.. note::

   Do not use the curve far above the largest flow of your data: the three shapes separate quickly there. With one part
   and a shift, the concentration is 0 below the shift. :class:`~watex.GapFiller` compares the curve with other methods, and
   uses straight parts only.

.. rubric:: References

.. [#hoffmann] The change of slope in 62 stations:

.. paper:: Hoffmann et al. (2020)
   :doi: 10.5194/esurf-8-661-2020

   Hoffmann, T. O., Baulig, Y., Fischer, H., Blöthe, J. (2020). Scale breaks of suspended sediment rating in large rivers in
   Germany induced by organic matter. *Earth Surface Dynamics*, **8**, 661–678.

.. code-dropdown:: /../scripts/generate_user_guide_two_parts.py
   :language: python
   :title: View the script of the figures on this page
