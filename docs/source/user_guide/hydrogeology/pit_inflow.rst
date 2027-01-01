.. _guide-pit-inflow:

Water of a mine: How much enters the pit
========================================

The pumps of a mine, and every project that uses its water, depend on one flow. :class:`~watex.PitInflow` estimates it from the size of the pit and the
ground around it:

.. code-block:: pycon

   >>> import watex as wx
   >>> pit = wx.PitInflow(
   ...     radius=150, depth=50, conductivity=(3e-7, 3e-6), recharge=100,
   ...     floor_conductivity=1e-7, rain=1200,
   ... ).fit()
   >>> print(round(pit.low_), round(pit.flow_), round(pit.high_))
   570 1011 2108

``depth`` is the height of water that the pumps remove: from the natural water table to the floor of the pit. The result is in m3/day, and it is a range,
because the conductivity of a rock is known with a range.

.. figure:: /images/user_guide/pit_inflow.png
   :alt: Section from the center of the pit to the distance where the water table is not changed.
   :align: center
   :width: 95%

   The water table falls toward the pit. Beyond the reach, the rain is enough to keep it at its place.

Theory
------

The method is that of Marinelli and Niccoli (2000). It adds two flows that do not mix.

**The walls.** The rain that reaches the water table, :math:`W`, falls on a ring around the pit and can only leave through the walls. Far enough, at the
distance :math:`r_0`, nothing changes. Between the two, the height of water :math:`h` follows the law of Darcy with flat flow lines:

.. math::
   :label: eq-pit-walls

   h_0^2 = h_p^2 + \frac{W}{K} \left[ r_0^2 \ln \frac{r_0}{r_p} - \frac{r_0^2 - r_p^2}{2} \right],
   \qquad Q_1 = \pi W \left( r_0^2 - r_p^2 \right)

:math:`h_0` is the ``depth``, :math:`h_p` the water kept in the pit, :math:`r_p` the ``radius`` and :math:`K` the ``conductivity``. WATex finds
:math:`r_0` first, then the flow.

**The floor.** Water also rises through the floor, as toward a disk:

.. math::
   :label: eq-pit-floor

   Q_2 = 4\, r_p\, \frac{K_2}{m} \left( h_0 - h_p \right), \qquad m = \sqrt{K_h / K_v}

with :math:`K_2` the ``floor_conductivity`` and :math:`m` from the ``anisotropy``. The rain on the pit, ``rain``, is added.

WATex was compared with a numerical solution of the walls for three conductivities: the flow differs by less than 0.1 percent. This checks the
calculation, not the ground. A real pit is not round, and the rock has fractures.

Each part of the flow
---------------------

.. code-block:: pycon

   >>> print(round(pit.walls_), round(pit.floor_), round(pit.rain_), round(pit.reach_))
   524 259 232 795

By default the floor is as permeable as the walls, and it then often gives most of the water:

.. code-block:: pycon

   >>> same = wx.PitInflow(150, 50, 1e-6, 100).fit()
   >>> print(round(same.walls_), round(same.floor_))
   545 2592

In crystalline rock, the fractures close with the depth, and the rock under the floor is tighter. Give ``floor_conductivity`` if a
:ref:`test between packers <guide-between-boreholes>` measured it. This is the value that changes the result the most.

Use the flow that the mine pumps today
--------------------------------------

A mine that already pumps has a better measure than any test: its flow. Give it to ``fit``, and WATex finds the conductivity of the whole rock around the
pit. Then make the pit deeper:

.. code-block:: pycon

   >>> settings = {"radius": 150, "recharge": 100, "rain": 1200}
   >>> today = wx.PitInflow(depth=50, conductivity=1e-6, **settings).fit(720)
   >>> print(f"{today.conductivity_:.2g}")
   1.4e-07
   >>> later = wx.PitInflow(depth=70, conductivity=today.conductivity_, **settings)
   >>> print(round(later.fit().flow_))
   939

Take the mean of a whole year. In a rainy month, a part of the flow is rain that will not come back.

Wells of the villages
---------------------

The pit also lowers the water of the wells around it. ``drawdown`` gives by how much, with the distance from the center:

.. code-block:: pycon

   >>> print(pit.drawdown([200, 300, 500, 800]).round(1))
   [26.  13.3  3.5  0. ]

A well that loses more than its height of water is dry. This is a reason to give water to this village first, and it must be in the study of the mine.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``conductivity``
     - to give
     - One value, or ``(low, high)``. From a :ref:`pumping test <guide-pumping>`, divide the transmissivity by the thickness
   * - ``recharge``
     - to give
     - Part of the rain that reaches the water table, in mm/year
   * - ``floor_conductivity``
     - as the walls
     - ``0`` for a tight rock
   * - ``anisotropy``
     - 1
     - More, if the layers are flat
   * - ``water_in_pit``
     - 0 m
     - The pit keeps a lake
   * - ``runoff``
     - 1
     - Less, if some of the rain evaporates or is led away

Limits of the method
--------------------

- The state is steady. In the first months, the ground also loses its stored water, and the pumps give more than this.
- A river, a fault full of water or a second pit near the first one are not in the equations. They need a numerical model of the site.
- The recharge has the same weight as the conductivity. Use a low and a high value, and compare.

In a terminal, use :ref:`watex pit-inflow <cli-pit-inflow>`.

.. code-dropdown:: /../scripts/generate_user_guide_mine_water.py
   :language: python
   :title: View the script of the figures of the mine pages
