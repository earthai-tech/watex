.. _guide-ip-clay:

IP: Clay or altered rock
========================

Clay is chargeable, but a chargeable zone is not always clay. A hard rock with a few
grains of clay or of metal can have a higher :term:`chargeability` than the clay itself.
This page shows how to avoid the mistake, and how sure the answer is.

Two chargeable zones
--------------------

The ground has 150 ohm.m and 4 mV/V. Clay lies between 30 and 55 m, with 20 ohm.m and
25 mV/V. A hard rock lies between 90 and 125 m, with 1000 ohm.m and 40 mV/V:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> clay = mesh.box(x=(30, 55), depth=(3, 14))
   >>> rock = mesh.box(x=(90, 125), depth=(5, 40))
   >>> rho, m = mesh.fill(150), mesh.fill(4)
   >>> rho[clay], m[clay] = 20, 25
   >>> rho[rock], m[rock] = 1000, 40
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> ip = wx.IP().fit(ground.simulate(plan, random_state=0))
   >>> ax = ip.plot("ip")

.. figure:: /images/user_guide/ip_clay_or_rock.png
   :alt: The rock is the most chargeable, and only the clay has a high normalized value.
   :align: center
   :width: 95%

   Resistivity, chargeability, and chargeability divided by the resistivity. The second
   view points to the rock, the third one to the clay.

In the second view, the strongest zone is the rock. Somebody who looks for clay in this view
alone gets the wrong place.

Normalized chargeability
------------------------

The chargeability compares two currents: the one that the grains hold back, and the one that
crosses the pores. In a hard rock the second one is small, so a few grains are enough for a
high value. The :term:`normalized chargeability` removes this effect:

.. math::
   :label: eq-normalized-chargeability

   m_n = \frac{m}{\rho}

With :math:`m` in mV/V and :math:`\rho` in ohm.m, :math:`m_n` is in mS/m. It follows the
surface of the grains (:ref:`theory-polarization`), and clay has the largest one:

.. code-block:: pycon

   >>> section = ip.section_
   >>> columns = ["resistivity", "chargeability", "normalized"]
   >>> places = {
   ...     "clay": ((33, 52), (5, 13)),
   ...     "ground": ((60, 80), (5, 13)),
   ...     "rock": ((97, 118), (11, 19)),
   ... }
   >>> for name, (x, depth) in places.items():
   ...     body = section["x"].between(*x) & section["depth"].between(*depth)
   ...     print(name, section[body][columns].median().round(2).tolist())
   clay [17.65, 25.84, 1.45]
   ground [149.01, 4.12, 0.03]
   rock [1159.51, 48.1, 0.04]

The rock has almost twice the chargeability of the clay, but its normalized value is more than
thirty times smaller, close to that of the ground. Read the three columns together:

.. list-table::
   :header-rows: 1
   :widths: 22 22 22 34

   * - Resistivity
     - Chargeability
     - Normalized
     - Think first of
   * - Low
     - Low
     - Low
     - Water in sand or in a fracture, fresh or salt
   * - Low
     - Medium or high
     - High
     - Clay, or metal
   * - High
     - High
     - Low
     - Hard rock with a few polarized grains
   * - High
     - Low
     - Low
     - Clean and dry, or hard rock

"Low" and "high" mean compared with the rest of the same line. WATex gives no universal limit,
because the values change with the water, the rock and the time window of the instrument.
The best scale is a borehole on the line.

Reliability of the answer
-------------------------

:meth:`~watex.IP.explore` finds many sections that explain the data. It takes less than a minute
here. Ask for the interval of each zone, then for the ground just under the clay, where a
borehole would look for water:

.. code-block:: pycon

   >>> ip = ip.explore(random_state=0)
   >>> zones = {
   ...     "clay": {"x": (33, 52), "depth": (5, 13)},
   ...     "under the clay": {"x": (33, 52), "depth": (17, 25)},
   ...     "ground": {"x": (60, 80), "depth": (5, 13)},
   ... }
   >>> for name, place in zones.items():
   ...     m = ip.zone(**place, value="chargeability")
   ...     print(f"{name}: {m['low']:.0f} to {m['high']:.0f} mV/V")
   clay: 29 to 36 mV/V
   under the clay: 6 to 14 mV/V
   ground: 3 to 5 mV/V

The clay and the ground do not overlap, so the clay is real. Its true value of 25 mV/V is a
little below its interval: these intervals leave out the error of the resistivity, so they are
too narrow. Use them to compare zones, and not as exact numbers.

Under the clay, the values are between the two. The true ground there has 4 mV/V, less than
the whole interval, because the section mixes it with the clay above. Do not write that the clay continues, and do not
write that it stops: write that this line does not say it.

.. warning::

   Pipes, fences and sulphide ore are conductive and polarized, as clay is. No column of the
   table separates them. Walk along the line, and note every metal object.

:ref:`example-water-or-clay` uses these steps to choose a drilling place, and
:ref:`guide-sip` separates more cases with several frequencies.

.. code-dropdown:: /../scripts/generate_user_guide_ip_clay_or_rock.py
   :language: python
   :title: View the script of the figure on this page
