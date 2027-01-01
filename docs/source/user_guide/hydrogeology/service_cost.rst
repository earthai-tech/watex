.. _guide-service-cost:

Water of a mine: Cover the costs
================================

A plan that works at full capacity often works on paper only. :class:`~watex.ServiceCost` finds the flow that covers the costs, then what happens when the flow and the prices
change. Write one line for each income and cost. The amounts here are invented, in francs:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lines = pd.DataFrame(
   ...     [
   ...         ("water sold", "income", "m3", 500, 450, 520, None),
   ...         ("chemicals", "cost", "m3", 190, 150, 260, None),
   ...         ("energy", "cost", "m3", 60, 45, 90, None),
   ...         ("staff", "cost", "year", 24e6, 22e6, 30e6, None),
   ...         ("analyses", "cost", "year", 6e6, 5e6, 9e6, None),
   ...         ("plant", "investment", None, 90e6, 80e6, 130e6, 12),
   ...     ],
   ...     columns=["name", "kind", "basis", "amount", "low", "high", "life"],
   ... )
   >>> full = wx.ServiceCost(700).fit(lines)
   >>> print(f"{full.result_:,.0f} {full.cost_:.0f} {full.break_even_:.0f}")
   26,375,000 397 411

At 700 m3/day, the service wins 26 million each year. It covers its costs from 411 m3/day. But a pump stops, the rain comes, people fetch water elsewhere. Say that the plant works at 50 to 100
percent, usually 80:

.. code-block:: pycon

   >>> cost = wx.ServiceCost(700, load=(0.5, 0.8, 1)).fit(lines)
   >>> print(f"{cost.low_:,.0f} {cost.result_:,.0f} {cost.high_:,.0f}")
   -9,930,834 13,600,000 17,829,689
   >>> print(round(cost.loss_chance_, 2))
   0.35

One year of three loses money, in a project that looked safe.

.. figure:: /images/user_guide/service_cost.png
   :alt: Result of the year for each flow, with its range and the flow that covers the costs.
   :align: center
   :width: 95%

   The line is the usual case. Most of the range is below it, because costs rise more easily than they fall.

What to work on first
---------------------

``effects_`` changes one value at a time, from its low end to its high end:

.. code-block:: pycon

   >>> print((cost.effects_.set_index("name") / 1e6).round(1).to_string())
                       low  high
   name
   load of the plant  -5.6  26.4
   chemicals          21.8  -0.7
   water sold          3.4  17.7
   energy             16.7   7.5
   staff              15.6   7.6
   plant              14.4  10.3
   analyses           14.6  10.6

.. figure:: /images/user_guide/service_cost_effects.png
   :alt: Result of the year at the two ends of the range of each value.
   :align: center
   :width: 95%

   ``cost.plot_effects()``: the longest bar is the first thing to measure, or to sign a contract for.

The load comes first, then the chemicals. A real quotation for the chemicals is worth more than a better estimate of the analyses.

Which price
-----------

``price`` gives the price that avoids a loss, with the chance that you accept:

.. code-block:: pycon

   >>> print(round(cost.price("water sold", chance=0.5)), round(cost.price("water sold", chance=0.1)))
   472 529

If families cannot pay it, the difference is the subsidy to ask for. Know it before the pumps are bought.

Theory
------

With :math:`V = 365\, q\, \lambda` the water of a year, :math:`q` the capacity and :math:`\lambda` the load, each line brings or takes an amount for a cubic metre,
:math:`a_i`, or for a year, :math:`F`:

.. math::
   :label: eq-service-cost

   B = V \sum_i s_i\, a_i - F, \qquad q_0 = \frac{F}{365 \sum_i s_i\, a_i}

:math:`s_i` is the ``share`` of the water that the line is about, and :math:`q_0` the flow that covers the costs. An investment :math:`I` that lasts :math:`n` years
costs :math:`I / n` each year, or, with a loan at the rate :math:`r`,

.. math::
   :label: eq-service-loan

   \frac{I\, r}{1 - \left( 1 + r \right)^{-n}}

Each random year draws every value from a triangle between ``low`` and ``high``, with its top at ``amount``.

.. code-block:: pycon

   >>> loan = wx.ServiceCost(700, rate=0.08).fit(lines)
   >>> print(round(loan.break_even_))
   460

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``load``
     - 1.0
     - Always. ``(low, usual, high)``, from the days that the mine really pumps
   * - ``rate``
     - none
     - The investment is paid with a loan
   * - ``share``, a column
     - 1
     - The line is about a part of the water, such as 0.07 for the water to drink
   * - ``low``, ``high``, columns
     - the amount
     - As soon as you have two quotations

``unit="station"`` counts stations instead of cubic metres, for a :ref:`network of probes <guide-station-power>`.

Limits of the method
--------------------

- The chance of a loss is worth what your ranges are worth. Invented ranges give an invented chance.
- The lines vary alone. In real life, energy and chemicals often rise together, and the risk is then higher.
- Taxes, inflation and the end of the mine are not included. When the mine stops pumping, who pays for the pumps?

In a terminal, use :ref:`watex service-cost <cli-service-cost>`.
