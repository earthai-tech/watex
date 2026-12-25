.. _example-salt:

Salt water near a borehole
==========================

On a coast, a borehole that pumps too much draws the sea towards it. When the water tastes salty, it is
too late. This study measures the same line each year, follows the salt under the ground, and gives the year
when the pump must slow down.

The ground is simulated, so the right answer is known. A sand between 4 and 20 m holds fresh water, and the borehole
is at 150 m. Below 8 m, salt water comes from the left, and advances by 20 m each year:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=40)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> lines = {}
   >>> fronts = {2023: 40, 2024: 60, 2025: 80, 2026: 100}
   >>> for seed, (year, front) in enumerate(fronts.items()):
   ...     rho = mesh.fill(30)
   ...     rho[mesh.box(depth=(0, 20))] = 80
   ...     rho[mesh.box(depth=(0, 4))] = 250
   ...     rho[mesh.box(x=(0, front), depth=(8, 20))] = 12
   ...     lines[str(year)] = wx.Ground2D(mesh, rho).simulate(
   ...         plan, noise=0.007, random_state=seed
   ...     )
   >>> lapse = wx.TimeLapse().fit(lines)
   >>> lapse.quality_.round(1)
         n_data  n_doubtful  data_change  misfit
   2024     522           3         26.4     1.0
   2025     522           2         42.3     1.0
   2026     522           2         54.1     1.0

Position of the salt each year
------------------------------

Choose a rule before looking at the figure. Here the salt has arrived where the resistivity has lost
half of its value, between 9 and 18 m:

.. code-block:: pycon

   >>> changes = lapse.changes_
   >>> deep = changes["depth"].between(9, 18)
   >>> along = changes[deep].groupby("x")[["2024", "2025", "2026"]].median()
   >>> reached = {year: along.index[along[year] < -50].max() for year in along}
   >>> {year: float(x) for year, x in reached.items()}
   {'2024': 58.75, '2025': 78.75, '2026': 98.75}

The answers are within 2 m of the true 60, 80 and 100 m.

.. figure:: /images/examples/salt_front.png
   :alt: The change of the resistivity in three years, and the position of the salt against time.
   :align: center
   :width: 100%

   Left: the change since 2023, with the front that moves to the right. Right: its position, continued to
   the borehole.

.. figure:: /images/examples/salt_rule.png
   :alt: Change of the resistivity along the line for three years, with the rule of 50 percent.
   :align: center
   :width: 85%

   The change between 9 and 18 m deep. Each year, the salt goes as far as the last point under the
   dashed line. Before 30 m, the salt was already there in 2023, so nothing falls.

Year of the arrival
-------------------

.. code-block:: pycon

   >>> years = np.array([int(year) for year in reached])
   >>> speed, start = np.polyfit(years, list(reached.values()), 1)
   >>> arrival = (150 - start) / speed
   >>> print(f"{speed:.0f} m each year, at the borehole in {arrival:.1f}")
   20 m each year, at the borehole in 2028.6

A straight line is the simplest forecast, and it is an optimistic one: near the pump the water moves faster. Act well
before this date.

Resistivity of the salt water
-----------------------------

How salty is it? With the same sand and the same clay, the resistivity of the ground follows that of its water. The fresh
water of the borehole has 25 ohm.m, which is 400 µS/cm:

.. code-block:: pycon

   >>> salty = lapse.zone(x=(65, 90), depth=(9, 18))["change"]
   >>> water = 25 * (1 + salty["2026"] / 100)
   >>> print(f"{water:.1f} ohm.m, or {10_000 / water:.0f} µS/cm")
   4.2 ohm.m, or 2364 µS/cm

.. figure:: /images/examples/salt_water.png
   :alt: Conductivity of the water in four years, from 400 to 2364.
   :align: center
   :width: 85%

   The water between 65 and 90 m. In 2025 the salt has reached only a part of this zone, so the value
   is between fresh and salty.

The conductivity is about six times that of the fresh water. The laboratory must confirm it, with a sample
and :ref:`its analysis <guide-water>`.

Decision
--------

The front is still 50 m away, so there is time. Pump less now, measure the line each year in the same season, and drill a
small borehole at 120 m, between the salt and the pump, to take samples. When the salt reaches it, stop the pump.

.. warning::

   The simulated front is sharp and moves evenly. A real one is wide, and follows the most permeable
   layers. A fall of the resistivity can also come from a rise of the water level or from a warmer ground. Only a
   sample of water proves the salt.

:ref:`guide-monitoring` explains the method, and :ref:`guide-monitoring-plan` the smallest change that a line can show.

.. code-dropdown:: /../scripts/generate_example_salt_near_a_borehole.py
   :language: python
   :title: View the script of the figures on this page
