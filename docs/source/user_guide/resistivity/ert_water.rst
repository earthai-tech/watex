.. _guide-ert-water:

ERT: Measure under a river or a lake
====================================

When the electrodes lie on the bottom, a part of the current flows in the water. If the calculation forgets it, the water becomes a false
layer in the ground. :meth:`~watex.ElectricalSurvey.with_water` says where the water is, and :class:`~watex.ERT` counts it:

.. code-block:: python

   line = wx.read_ert("river.xlsx", topography=bottom)
   ert = wx.ERT(error="auto").fit(line.with_water(15, level=11))

.. figure:: /images/user_guide/ert_river.png
   :alt: Two sections of a line across a river. With the water, the mud under it is as on the sides. Without it, a false conductive layer fills the bed.
   :align: center
   :width: 100%

   Simulated line across a river of 15 ohm.m. The ground has 4 m of mud at 80 ohm.m over a rock of 600 ohm.m, with a fractured zone of 60 ohm.m from 34 to
   46 m. Top: with the water. Bottom: the same measurements, taken as dry ground.

The misfit is 2 percent in both cases, so it does not warn you. Even with the water, the rock on the two sides of the zone comes out weaker than it is, and the zone
wider and less conductive: this is the usual blur at depth.

Say where the water is
----------------------

You need two things from the field: the resistivity of the water, with a conductivity meter, and the elevation of its surface. The topography is that of the
bottom, at the electrodes and between them. Electrodes above the level are on dry ground.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> bottom = pd.DataFrame(
   ...     {"x": [0, 16, 30, 50, 64, 94], "elevation": [13, 13, 7, 7, 13, 13]}
   ... )
   >>> plan = wx.make_survey("schlumberger", n_electrodes=48, spacing=2)
   >>> river = plan.with_topography(bottom).with_water(15, level=11)
   >>> river.water
   Water(resistivity=15.0, level=11.0, x=None)

Over a flat bottom, ``with_water(15, depth=4)`` is shorter. If dry ground behind a dyke is lower than the water, give the two ends of the water with ``x``.

.. tip::

   For a conductivity in µS/cm, the resistivity in ohm.m is 10,000 divided by it: 667 µS/cm is 15 ohm.m. Take the value that was measured, not the one
   corrected to 25 °C.

See what the water changes
--------------------------

Simulate your line before you go. Here the mud under the river, with the water and without it:

.. code-block:: pycon

   >>> mesh = wx.Mesh2D.from_survey(river)
   >>> rho = mesh.fill(600)
   >>> rho[mesh.box(depth=(0, 4))] = 80
   >>> rho[mesh.box(x=(34, 46), depth=(4, 30))] = 60
   >>> line = wx.Ground2D(mesh, rho).simulate(river, noise=0.02, random_state=0)
   >>> def mud(ert):
   ...     table = ert.section_
   ...     part = table["x"].between(36, 44) & (table["depth"] < 3)
   ...     return round(table[part]["resistivity"].median(), -1)
   >>> counted = wx.ERT(error="auto").fit(line)
   >>> line.known = {}
   >>> forgotten = wx.ERT(error="auto").fit(line)
   >>> print(f"{mud(counted):.0f} ohm.m, and {mud(forgotten):.0f} without the water")
   70 ohm.m, and 10 without the water

The true mud has 80 ohm.m.

Know the limits
---------------

- **A conductive water hides the ground.** The more it conducts, the less current goes under it. Under 2 m of water at 1 ohm.m, a mud of 60 ohm.m came out at 79 to
  114 ohm.m, with measurements of 2 percent of error. Use ``error="auto"``, and longer dipoles.
- **The water has one resistivity.** Where fresh water lies over salt water, take the value near the bottom.
- **The river does not change across the line.** Close to a bend or a bridge pier, be careful.
- **Dates of monitoring need the same water.** :class:`~watex.TimeLapse` refuses two dates whose water is not the same. Invert each one with :class:`~watex.ERT`.
- **Only the solver of WATex counts the water.** The solvers of pyGIMLi and SimPEG, and :class:`~watex.ERT3D`, refuse these lines.

If the electrodes **float**, do not use ``with_water``: they are on the surface, and the water is the first layer of the section. Give it as a
:class:`~watex.KnownZone`, or let the file say it (:ref:`guide-ert-res2dinv-file`).

How it was tested
-----------------

Over flat layers, the response has an exact solution. With 0.3 to 60 m of water, from 0.3 to 300 ohm.m, and four arrays, the largest difference was 0.8 percent. For
a river with two dry sides, no exact solution exists: pyGIMLi, on the same ground, gave the same values within 0.2 percent for most measurements, and 2.1 percent for the worst.

.. note::

   These are calculated lines. No line measured under a real river was tested yet.

.. code-dropdown:: /../scripts/generate_user_guide_ert_water.py
   :language: python
   :title: View the script of the figure on this page
