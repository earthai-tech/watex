.. _example-reservoir:

Life of a reservoir on a muddy river
====================================

A dam stops the water, and the soil that the water carries. Year after year, the soil takes the place of the water. Before a dam is built, one question decides
if it is worth its price: how long before the reservoir is half full of soil?

The river is real: the Mara in Kenya, at the New Mara Bridge, with the public data of :ref:`guide-suspended-matter`. The dam is not. It is an exercise, with a reservoir of 5 million m³.

Soil that arrives each year
---------------------------

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> curve = wx.TurbidityCurve().fit(wx.datasets.load_mara_samples())
   >>> river = curve.transform(wx.datasets.load_mara())
   >>> flux = wx.SedimentFlux().fit(river)
   >>> yearly = flux.daily_ * 365.25
   >>> print(f"{yearly:,.0f} t each year, measured {flux.covered_:.0f} % of the time")
   267,627 t each year, measured 26 % of the time

Tonnes are not a volume. Two more numbers are needed, and nobody measured them here: the part of the soil that the reservoir keeps, and the weight of one m³ of
mud. The load of a usual year is uncertain too. Take a middle value and two extremes for the three, and adapt them to your site:

.. code-block:: pycon

   >>> volume = 5_000_000
   >>> cases = {
   ...     "slow": {"tonnes": 0.7 * yearly, "kept": 0.7, "density": 1.4},
   ...     "middle": {"tonnes": yearly, "kept": 0.85, "density": 1.2},
   ...     "fast": {"tonnes": 1.3 * yearly, "kept": 0.95, "density": 1.0},
   ... }
   >>> def years_to_half(tonnes, kept, density):
   ...     return volume / 2 / (tonnes * kept / density)
   >>> for name, case in cases.items():
   ...     print(f"{name}: half full of soil in {years_to_half(**case):.0f} years")
   slow: half full of soil in 27 years
   middle: half full of soil in 13 years
   fast: half full of soil in 8 years

.. figure:: /images/examples/reservoir_life.png
   :alt: Volume of water that stays in the reservoir with the years, for three cases.
   :align: center
   :width: 90%

   The volume that stays for the water. The dashed line is half of the reservoir.

A dam is often planned for 50 years. Even the slow case does not reach it, so this reservoir is too small for this river, or it needs a way to let the soil pass.

Hours that carry the soil
-------------------------

The soil does not arrive evenly. Put the hours in order, from the muddiest to the clearest, and look at what the first ones carry:

.. code-block:: pycon

   >>> hours = flux.series_.dropna(subset=["flux"])
   >>> hours = hours.sort_values("flux", ascending=False)
   >>> first = hours.head(round(0.05 * len(hours)))
   >>> soil = float(first["flux"].sum() / hours["flux"].sum())
   >>> water = float(first["flow"].sum() / hours["flow"].sum())
   >>> print(f"5 % of the time carries {soil:.0%} of the soil and {water:.0%} of the water")
   5 % of the time carries 43% of the soil and 11% of the water

.. figure:: /images/examples/reservoir_hours.png
   :alt: Part of the soil and of the water against the part of the time, from the muddiest hours.
   :align: center
   :width: 80%

   The soil and the water that pass in the muddiest hours. The space between the two curves is what a gate can win.

Gates opened during the floods
------------------------------

If low gates let the river pass during these hours, the reservoir loses a little water and avoids much soil:

.. code-block:: pycon

   >>> for name, case in cases.items():
   ...     opened = case | {"tonnes": case["tonnes"] * (1 - soil)}
   ...     print(f"{name}: {years_to_half(**case):.0f}, then {years_to_half(**opened):.0f} years")
   slow: 27, then 47 years
   middle: 13, then 23 years
   fast: 8, then 13 years

.. figure:: /images/examples/reservoir_gates.png
   :alt: Years before the reservoir is half full, with and without the opening of the gates.
   :align: center
   :width: 80%

   The years before half of the reservoir is lost, with the gates closed and with the gates open in 5 percent of the time.

Decision
--------

- Do not build this reservoir without low gates and a turbidity sensor upstream, which says when to open them.
- Even with them, plan a larger volume, or a place on a clearer branch of the river. :ref:`tutorial-mara` shows where the soil enters.
- Measure the depth of the reservoir each five years. It replaces the numbers that nobody measured.

.. warning::

   The sensor was often absent, so the mean of the year is not well known, and one large flood can bring the soil of several years. The gates send the soil downstream at once,
   which can harm the fish and the people who live there. Real gates also let less soil pass than this calculation, because a part has already settled.

:ref:`guide-suspended-matter` explains the flux, and :ref:`guide-missing-river-data` how to complete the series.

.. code-dropdown:: /../scripts/generate_example_life_of_a_reservoir.py
   :language: python
   :title: View the script of the figures on this page
