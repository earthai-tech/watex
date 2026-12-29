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
- **Only the solver of WATex counts the water.** The solvers of pyGIMLi and SimPEG refuse these lines. :class:`~watex.ERT3D` counts it too, see :ref:`guide-volume-boreholes`.

If the electrodes **float**, do not use ``with_water``: they are on the surface, and the water is the first layer of the section. Give it as a
:class:`~watex.KnownZone`, or let the file say it (:ref:`guide-ert-res2dinv-file`).

Compare on a real lake
----------------------

The Leibniz Institute for Applied Geophysics (Hannover, Germany) put 48 electrodes on the bottom of the Feldungel lake, near Osnabrück, from one shore to the
other. The water is up to 2.6 m deep, and has 22.5 ohm.m.

.. code-block:: python

   lake = wx.read_ert("lake.ohm").with_water(22.5, level=0)
   ert = wx.ERT(error="auto", flatness=2).fit(lake)

.. figure:: /images/user_guide/ert_real_lake.png
   :alt: Two sections of the lake. With the water, the sediments have 20 to 40 ohm.m. Without it, they have 10 to 20.
   :align: center
   :width: 100%

   658 real measurements. Top: with the water. Bottom: taken as dry ground, where the water becomes a false layer of about 10 to 20 ohm.m in the sediments.

The misfit is 1.3 percent in both sections. In the middle of the lake:

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * - Depth under the bottom
     - Water of 22.5 ohm.m
     - Taken as dry ground
     - Water of 35 ohm.m
   * - 0 to 1 m
     - 29 ohm.m
     - 11 ohm.m
     - 19 ohm.m
   * - 1 to 2 m
     - 40 ohm.m
     - 19 ohm.m
     - 29 ohm.m
   * - 2 to 4 m
     - 74 ohm.m
     - 55 ohm.m
     - 66 ohm.m
   * - 4 to 8 m
     - 107 ohm.m
     - 115 ohm.m
     - 110 ohm.m

The last column has a wrong resistivity of the water, and the misfit is again 1.3 percent. So the line can not find this value by itself: measure it in the field.

Nobody drilled in this lake, so the true ground is not known. We gave the same line and the same water to pyGIMLi. Its inversion is close to that of WATex: the correlation
is 0.97, and the resistivities usually differ by 10 percent. The tutorial of BERT, by the authors of the measurements, shows the same soft sediments over a more resistive ground.

How it was tested
-----------------

Over flat layers, the response has an exact solution. With 0.3 to 60 m of water, from 0.3 to 300 ohm.m, and four arrays, the largest difference was 0.8 percent. For
a simulated river with two dry sides and for the section of the real lake, pyGIMLi calculated the same voltages within 0.2 percent for most measurements, and 2.3 percent for the
worst.

The mesh has a column just where the water ends, so a river can have dry sides, and several arms between hills. Against a mesh with cells 3 to 4 times smaller, the
largest difference was 1 percent for a river, and 6 percent for three arms between hills with slopes of 40 degrees. If the water is very salty, use more cells there, such as ``settings={"cells": 6}``.

.. seealso::

   The data of the lake: W. Südekum and T. Günther, Leibniz Institute for Applied Geophysics, in the `example data of pyGIMLi
   <https://github.com/gimli-org/example-data>`__, CC BY 4.0. Günther, T. and Rücker, C.: *Boundless Electrical Resistivity Tomography: the user tutorial*, "The lake
   case".

.. code-dropdown:: /../scripts/check_real_lake.py
   :language: python
   :title: View the script of the real lake

.. code-dropdown:: /../scripts/generate_user_guide_ert_water.py
   :language: python
   :title: View the script of the figure on this page
