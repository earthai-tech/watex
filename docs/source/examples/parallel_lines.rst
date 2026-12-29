.. _example-parallel:

Ore zone across parallel lines
==============================

One line of :ref:`IP <guide-ip>` shows a polarized zone. Ore is worth a study only if the zone
continues, so the team measures six parallel lines, 60 m apart, and a seventh one across them. Which way does the zone go,
where does it stop, and where should the first borehole be?

The ground is simulated, so the right answer is known. A band of clay conducts the current well. Beside it, a rock with a
little sulfide conducts almost as badly as the hard rock, but stores charges: 45 mV/V, from 8 to 45 m deep, between 50 and 250 m north.
Both go to the north, with a small angle to the east:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=10)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> def measure(start, end, seed):
   ...     cells = mesh.centers
   ...     part = cells["x"].clip(0, 310) / 310
   ...     x = start[0] + part * (end[0] - start[0])
   ...     y = start[1] + part * (end[1] - start[1])
   ...     side, depth = x - (120 + 0.3 * y), cells["depth"]
   ...     clay = side.between(-65, -20) & (depth < 25)
   ...     ore = side.between(0, 35) & y.between(50, 250)
   ...     ore &= depth.between(8, 45)
   ...     rho = np.select([clay, ore, depth < 6], [40, 700, 250], 900)
   ...     m = np.select([clay, ore], [5, 45], 3)
   ...     ground = wx.Ground2D(mesh, rho, chargeability=m)
   ...     return ground.simulate(plan, noise=0.02, random_state=seed)

Seven lines at their places
---------------------------

Each line is fitted alone. The path has the coordinates (easting, northing) of its two ends. An ore body often has clear sides, so
``style="blocky"`` fits better than the smooth default:

.. code-block:: pycon

   >>> places = {f"L{i + 1}": [(0, 60 * i), (310, 60 * i)] for i in range(6)}
   >>> places["C1"] = [(185, -5), (185, 305)]
   >>> lines = {}
   >>> for i, (name, path) in enumerate(places.items()):
   ...     ip = wx.IP(style="blocky").fit(measure(*path, seed=i))
   ...     lines[name] = (ip, path)
   >>> view = wx.View3D(lines, name="chargeability")
   >>> view
   View3D(7 lines, 6 crossings, 0 boreholes)
   >>> file = view.save("chargeability.html")

With your own files, replace the simulation by ``wx.IP().fit("L1.dat")``, and take the two ends of each line from the GPS.

The resistivity first. Drag the figure to turn it, and use the wheel to enlarge it:

.. raw:: html

   <iframe class="wx-view3d" src="../_static/view3d/parallel_resistivity.html" title="Resistivity of seven lines in 3D" loading="lazy"></iframe>

The clay is the clear blue band on the six parallel lines. Nothing shows the ore. Now the chargeability of the same lines:

.. raw:: html

   <iframe class="wx-view3d" src="../_static/view3d/parallel_chargeability.html" title="Chargeability of seven lines in 3D" loading="lazy"></iframe>

The clay is almost gone, and another zone appears beside it, on four of the six lines. In a report on paper, a
picture does the same. ``spacing="auto"`` moves the lines apart when one hides the next:

.. code-block:: pycon

   >>> parallel = ["L1", "L2", "L3", "L4", "L5", "L6"]
   >>> ax = view.plot(lines=parallel, spacing="auto")

.. figure:: /images/examples/parallel_resistivity.png
   :alt: Six parallel resistivity sections. A conductive band moves to the right from one line to the next.
   :align: center
   :width: 100%

   Resistivity. The conductive band is the clay.

.. figure:: /images/examples/parallel_chargeability.png
   :alt: Six parallel chargeability sections. Four have a strong zone, and the first and the last have none.
   :align: center
   :width: 100%

   Chargeability. The zone is on lines L2 to L5, and not on L1 and L6.

Direction and ends of the zone
------------------------------

A figure shows the zone, and a table gives its place. Take the blocks over 15 mV/V, five times the usual value of this rock, between
10 and 35 m deep:

.. code-block:: pycon

   >>> zones = {}
   >>> for name in parallel:
   ...     section = lines[name][0].section_
   ...     deep = section[section["depth"].between(10, 35)]
   ...     zone = deep.loc[deep["chargeability"] > 15, "x"]
   ...     if len(zone):
   ...         zones[name] = {
   ...             "northing": places[name][0][1],
   ...             "from": zone.min(),
   ...             "to": zone.max(),
   ...         }
   >>> zones = pd.DataFrame(zones).T
   >>> zones
       northing   from     to
   L2      60.0  137.5  172.5
   L3     120.0  157.5  187.5
   L4     180.0  177.5  207.5
   L5     240.0  197.5  227.5

The middle of the zone moves to the east at each line. A straight line through the middles gives the direction:

.. code-block:: pycon

   >>> middle = (zones["from"] + zones["to"]) / 2
   >>> slope, start = np.polyfit(zones["northing"], middle, 1)
   >>> print(f"{slope:.2f} m to the east for each metre to the north")
   0.32 m to the east for each metre to the north

The true value is 0.30. The zone is on L2 and L5, but not on L1 and L6. So it is at least 180 m long and at most
300 m, and the true length is 200 m. More lines to the north or to the south would find nothing.

.. figure:: /images/examples/parallel_plan.png
   :alt: Map of the seven lines, with the polarized part of each one between the sides of the true ore.
   :align: center
   :width: 85%

   The polarized part of each line on the map. The dashed lines are the sides of the true ore.

Line across the others
----------------------

The six lines could all have the same error, for example a bad cable. ``C1`` is another measurement of the same ground, so it is a real check:

.. code-block:: pycon

   >>> section = lines["C1"][0].section_
   >>> deep = section[section["depth"].between(10, 35)]
   >>> zone = deep.loc[deep["chargeability"] > 15, "x"] - 5
   >>> print(f"C1: from {zone.min():.0f} to {zone.max():.0f} m north")
   C1: from 102 to 212 m north

At 185 m east, the true ore goes from 100 to 217 m north. ``C1`` agrees with the other lines, and it is worth its day in the field.

The first borehole goes to the middle of the zone, on a measured line, and not between two lines: on ``L3`` or ``L4``.
At 172 m on ``L3``, a borehole of 45 m would cross the ore from 8 m to its bottom.

.. warning::

   Polarized does not mean rich. Graphite and some clays are polarized too, and IP does not give the quantity of metal. The lines say where to
   drill first, and only the samples of the borehole say what is there. On real lines the IP is also more noisy than here:
   use the :ref:`decay curves <guide-processing-decays>` before the inversion, and do not follow a spot that only one line shows.

:ref:`guide-view3d` explains all the options of the 3D views, and :ref:`guide-ip-ore` the inversion for ore.

.. code-dropdown:: /../scripts/generate_example_parallel_lines.py
   :language: python
   :title: View the script of the figures on this page
