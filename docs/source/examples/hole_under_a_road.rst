.. _example-road-hole:

Hole under a road
=================

A water pipe leaked for months under a road, and the driver of a truck felt the ground move. Water may have carried the soil
away and left a hole. This study looks for it from the surface, says how small a hole the line can see, and chooses where to drill.

The road is simulated, so the right answer is known. Under 0.8 m of road there is a silty soil of 120 ohm.m, then rock at 7 m.
A hole 3 m wide is at 42 m, between 2 and 4.5 m deep. An old trench full of gravel, between 15 and 24 m, is harmless:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=1.5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def measure(width, seed=0):
   ...     rho = mesh.fill(120)
   ...     rho[mesh.box(depth=(0, 0.8))] = 400
   ...     rho[mesh.box(depth=(7, np.inf))] = 600
   ...     rho[mesh.box(x=(15, 24), depth=(0.8, 2.2))] = 700
   ...     if width:
   ...         ends = (42 - width / 2, 42 + width / 2)
   ...         rho[mesh.box(x=ends, depth=(2, 4.5))] = 20_000
   ...     return wx.Ground2D(mesh, rho).simulate(plan, random_state=seed)
   >>> ert = wx.ERT().fit(measure(3))

Two resistive places
--------------------

Air does not conduct the current, so a hole is resistive. Gravel is resistive too. Compare the two places at two depths:

.. code-block:: pycon

   >>> section = ert.section_
   >>> def median(x, depth):
   ...     part = section["x"].between(*x) & section["depth"].between(*depth)
   ...     return round(float(section["resistivity"][part].median()))
   >>> for name, x in {"trench": (16, 23), "42 m": (41, 43), "beside": (50, 60)}.items():
   ...     print(f"{name:7} {median(x, (1, 2)):4} above, {median(x, (3, 4.5)):4} below")
   trench   558 above,  116 below
   42 m     284 above,  360 below
   beside   139 above,  109 below

.. figure:: /images/examples/road_hole.png
   :alt: Section under the road with a resistive trench near the surface and a resistive zone at 42 m.
   :align: center
   :width: 100%

   The section under the road. The dashed boxes are the simulated trench and hole.

The trench stops at 2 m, and the soil below is normal. At 42 m, the ground is resistive below 3 m, where nothing was built. This is the
place to fear. The plan of the old works would confirm the trench, so ask for it first.

The section gives about 300 ohm.m for a hole full of air, whose true value is far higher. The current goes around the hole, and the method
spreads what it sees over a larger place. So never wait for a very high value.

.. figure:: /images/examples/road_depths.png
   :alt: Resistivity with depth at the trench, at 42 m and beside them.
   :align: center
   :width: 80%

   The resistivity with depth at the three places. The trench rises above 2 m, and the hole below.

Smallest hole that shows
------------------------

A line that shows nothing does not prove that the road is safe. Make the hole smaller, and look at the same place:

.. code-block:: pycon

   >>> def rise(width):
   ...     table = wx.ERT().fit(measure(width)).section_
   ...     table = table[table["depth"].between(2, 4.5)]
   ...     along = table.groupby("x")["resistivity"].median()
   ...     normal = along[along.index > 50].median()
   ...     return float(along[(along.index > 41) & (along.index < 43)].max() / normal)
   >>> rises = {width: rise(width) for width in (0, 0.75, 1.5, 3, 4.5)}
   >>> {width: round(value, 1) for width, value in rises.items()}
   {0: 1.0, 0.75: 1.7, 1.5: 2.2, 3: 3.6, 4.5: 6.0}

.. figure:: /images/examples/road_smallest.png
   :alt: Resistivity over the hole divided by the normal value, for five widths of the hole.
   :align: center
   :width: 80%

   The resistivity over the hole, divided by that of the soil beside it. On a real road the soil changes too, so
   a rise under the dashed line, twice the normal value, could be missed.

With electrodes every 1.5 m, this line sees holes that are at least 1.5 m wide at this depth, if the soil is as regular as here. For smaller ones, put
the electrodes closer, or use a ground radar where the soil has little clay.

Decision
--------

1. Close the lane between 38 and 46 m today. This costs little.
2. Drill a small hole at 42 m, down to 5 m, from outside the dangerous place, and note if the tool falls.
3. Drill a second one at 55 m, where the section is normal. Without it, nobody knows what "normal" is.

.. warning::

   The line sees only what is under it, and a little beside. Measure a second line on the other lane. A
   section never declares a road safe: that is the decision of an engineer, after the drilling.

:ref:`guide-ert` explains the section, and :ref:`guide-survey-limits` how to find the limit of a line before the field.

.. code-dropdown:: /../scripts/generate_example_hole_under_a_road.py
   :language: python
   :title: View the script of the figures on this page
