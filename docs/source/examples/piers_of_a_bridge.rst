.. _example-bridge:

Piers of a bridge
=================

A road must cross a river 35 m wide, and each pier must stand on the rock. Drilling from a boat is slow and expensive, so the engineer can pay for two boreholes, not for ten. This study puts the electrodes on the
bottom of the river, follows the top of the rock from one bank to the other, and says where to use these two boreholes.

The river is simulated. Its water has 30 ohm.m, measured with a conductivity meter, and is up to 3.5 m deep. The rock, of 1200 ohm.m, is under 3 to 8 m of mud: an old bed of the river is hidden
between 84 and 96 m.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> bottom = pd.DataFrame(
   ...     {
   ...         "x": [0, 58, 68, 92, 102, 141],
   ...         "elevation": [104, 103, 98, 97.5, 103, 104],
   ...     }
   ... )
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=3)
   >>> plan = plan.with_topography(bottom).with_water(30, level=101)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(1200)
   >>> places = [0, 60, 72, 80, 86, 92, 141]
   >>> depths = [5, 4, 3, 3, 8, 8, 6]
   >>> for x in range(0, 141, 3):
   ...     mud = float(np.interp(x + 1.5, places, depths))
   ...     rho[mesh.box(x=(x, x + 3), depth=(0, mud))] = 70
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

Rock under the river
--------------------

The survey knows the water, so the section begins at the bottom of the river. ``find_rock`` gives the thickness of the mud at each place where a pier could stand:

.. code-block:: pycon

   >>> ert = wx.ERT(style="sharp", error="auto").fit(line)
   >>> rock = ert.find_rock()
   >>> piers = pd.DataFrame({"x": [66, 72, 78, 84, 90, 96]})
   >>> piers["mud"] = np.interp(piers["x"], rock["x"], rock["depth"])
   >>> piers["simulated"] = np.interp(piers["x"], places, depths)
   >>> piers.round(1)
       x  mud  simulated
   0  66  3.2        3.5
   1  72  3.2        3.0
   2  78  3.7        3.0
   3  84  7.8        6.3
   4  90  8.8        8.0
   5  96  9.0        7.8

.. figure:: /images/examples/bridge_section.png
   :alt: Section across the river. The rock is shallow on the left and falls into a hidden channel near 90 m.
   :align: center
   :width: 100%

   The section under the river. The black line is the rock that was found, and the white one the simulated rock.

The bottom of the river is nearly flat, and nothing on the surface shows the old bed. The section does: the mud is 3 to 4 m thick on the left, and about 8 m after 84 m. In the old bed, the rock was
found 0.8 to 1.5 m too deep, so these depths choose a place, and do not give the length of a pile.

.. figure:: /images/examples/bridge_piers.png
   :alt: Water and mud over the rock at six places. Three places need less than 7 m, the others 10 to 12 m.
   :align: center
   :width: 80%

   What a pier must cross before the rock, from the level of the river. The black marks are the simulated rock.

Error on the water
------------------

Suppose that nobody measured the water, and that a value of 60 ohm.m was guessed:

.. code-block:: pycon

   >>> guess = wx.ERT(style="sharp", error="auto")
   >>> other = guess.fit(line.with_water(60, level=101)).find_rock()
   >>> shift = np.interp(piers["x"], other["x"], other["depth"]) - piers["mud"]
   >>> print("largest change:", round(float(shift.abs().max()), 1), "m")
   largest change: 0.7 m

.. figure:: /images/examples/bridge_waters.png
   :alt: Top of the rock with the measured and the guessed water. The two lines are close.
   :align: center
   :width: 90%

   The top of the rock with the measured water and with the guessed one.

Here the rock moves by less than a metre, and the old bed stays at its place. The choice does not change, because the mud conducts as the water does and the rock is far more resistive. The resistivity of the mud does change, and
:ref:`guide-ert-water` shows how much. A salty water would hide more, so measure it: it takes one minute.

Decision
--------

1. Put the pier of the river between 66 and 78 m, where the rock is 3 to 4 m under the mud.
2. Cross the part from 80 to 100 m with one span, without a pier in the old bed.
3. Use the first borehole at 72 m, to confirm the rock and its strength. Use the second one near 90 m, to check the old bed: if the rock is shallow there, the section is wrong and all the plan must be seen again.
4. Give the depth of these two boreholes to :meth:`~watex.ERT.refine`, and draw the rock again.

.. warning::

   The resistivity finds the top of the rock, and not its strength. A river also digs around its piers during the floods. The foundation is the work of an engineer, with the boreholes and a study of the river.

:ref:`guide-ert-water` explains the electrodes under water, and :ref:`guide-ert-find-rock` the usual error of the top of the rock.

.. code-dropdown:: /../scripts/generate_example_piers_of_a_bridge.py
   :language: python
   :title: View the script of the figures on this page
