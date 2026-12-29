.. _example-cavity:

Cavity between two boreholes
============================

A building will stand on limestone. Two boreholes, 12 m apart, found good rock down to 24 m, and the heaviest column falls between them. Limestone has cavities, often full of clay. Can one be hidden between two good boreholes? This study
looks from the ground first, and then from inside the two boreholes.

The ground is simulated: 4 m of soil at 100 ohm.m over a limestone of 800 ohm.m. A cavity full of clay, of 30 ohm.m, is between 45 and 49.5 m, from 11 to 16 m deep. The boreholes are at 41 and 53 m, and miss it:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> def measure(plan):
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     rho = mesh.fill(800)
   ...     rho[mesh.box(depth=(0, 4))] = 100
   ...     rho[mesh.box(x=(45, 49.5), depth=(11, 16))] = 30
   ...     ground = wx.Ground2D(mesh, rho)
   ...     return ground.simulate(plan, noise=0.02, random_state=0)

Line on the ground
------------------

The usual line has 48 electrodes, one each 2 m. Compare the rock over the cavity with the rock farther along the line:

.. code-block:: pycon

   >>> line = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=2)
   >>> ground = wx.ERT(style="sharp", error="auto").fit(measure(line))
   >>> def rock(ert, x, depth):
   ...     table = ert.section_
   ...     part = table["x"].between(*x) & table["depth"].between(*depth)
   ...     return round(float(table["resistivity"][part].median()), -1)
   >>> rock(ground, (45, 49), (6, 10)), rock(ground, (25, 35), (6, 10))
   (560.0, 720.0)

The rock is a fifth less resistive in the middle, but it still looks like good limestone, and the section ends at 10 m, above the cavity. An engineer would not stop a building for this.

Electrodes in the boreholes
---------------------------

Both boreholes are still open, with a plastic casing full of holes. Each one takes 16 electrodes, one each 1.5 m, and 17 more stay on the ground:

.. code-block:: pycon

   >>> depths = np.arange(1, 25, 1.5)
   >>> plan = wx.make_borehole_survey(
   ...     {41: depths, 53: depths}, stations=range(31, 64, 2)
   ... )
   >>> between = wx.ERT(style="sharp", error="auto").fit(measure(plan))
   >>> rock(between, (46, 48), (11, 16)), rock(between, (54, 56), (11, 16))
   (390.0, 830.0)
   >>> table = between.section_
   >>> inside = table[table["x"].between(43, 51) & table["depth"].between(6, 22)]
   >>> lowest = inside.loc[inside["resistivity"].idxmin()]
   >>> print(f"lowest at {lowest['x']:.0f} m, {lowest['depth']:.0f} m deep")
   lowest at 48 m, 13 m deep

.. figure:: /images/examples/cavity_sections.png
   :alt: Two sections. The line on the ground stops above the cavity. The section between the boreholes is least resistive at the cavity.
   :align: center
   :width: 90%

   Top: the line on the ground. Bottom: the electrodes in the two boreholes, which are the white dots. The dashed box is the simulated cavity.

Now the rock between the boreholes has half the resistivity of the rock beside them, and the lowest value is inside of the cavity. The clay has 30 ohm.m and the section gives more than ten times that: the current goes around, and the section shows
**where** much better than **what**. The zone also looks higher than it is, so do not measure the cavity on this picture.

.. figure:: /images/examples/cavity_depths.png
   :alt: Resistivity with depth at the middle, with the cavity and without it.
   :align: center
   :width: 80%

   The rock at 47 m, and what the same survey would give without a cavity.

Smallest cavity that shows
--------------------------

The script of this page makes the cavity smaller, and looks at how much the resistivity falls in the middle:

.. figure:: /images/examples/cavity_smallest.png
   :alt: Fall of the resistivity for five widths of the cavity, from 0 to 53 percent.
   :align: center
   :width: 80%

   The fall of the resistivity at the depth of the cavity, for five widths. The height is always 5 m.

Limestone changes by itself, by 20 percent or more. So with boreholes 12 m apart, a cavity less than about 3 m wide can stay hidden. For a smaller one, the boreholes must be closer.

Decision
--------

1. Do not put the column on this place yet.
2. Drill a third borehole at 47 m, down to 20 m. It costs less than the survey of the whole site again, and it is the only proof.
3. If it meets clay, the engineer chooses: fill the cavity, go under it with piles, or move the column.
4. If it meets good rock, put electrodes in it too. Two gaps of 6 m see a cavity that one gap of 12 m misses.

.. warning::

   An **empty** cavity is resistive, and not conductive. Look for the two signs. And do not use a borehole with a metal casing: the current would follow the metal.

:ref:`guide-ert-electrodes-in-boreholes` explains how to prepare and read these measurements, and :ref:`example-road-hole` looks for a hole near the surface.

.. code-dropdown:: /../scripts/generate_example_cavity_between_two_boreholes.py
   :language: python
   :title: View the script of the figures on this page
