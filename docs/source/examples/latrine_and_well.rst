.. _example-latrine:

Days from a latrine to a well
=============================

A school wants latrines, and the only free place is 40 m from the well, on the side where the water comes from. Is it far enough? A distance in metres does not
answer, because water can need one week or one year for it. Germs die with time. Several countries therefore ask for 50 days between a source of
germs and a well. This study counts the days.

The ground is simulated, so the right answer is known. A sand between 3 and 9 m lets the water pass ten times faster than the silt above it. The latrine is at 10 m on the
line, and the well at 50 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=25, spacing=2.5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> k = mesh.fill(3e-5)
   >>> k[mesh.box(depth=(3, 9))] = 3e-4
   >>> k[mesh.box(depth=(9, np.inf))] = 1e-5
   >>> line = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4).simulate(plan, random_state=0)
   >>> places = [(x, d) for x in (10, 30, 50) for d in (2.5, 5, 7.5, 10, 12.5)]
   >>> tests = wx.simulate_flow_tests(mesh, k, places, random_state=0)

``line`` is what the resistivity meter gives, and ``tests`` the short pumping tests at five depths of three boreholes.

Permeability of each layer
--------------------------

:class:`~watex.HydraulicSection` joins the two:

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> water = wx.HydraulicSection().fit(tests, guide=ert)
   >>> section = water.section_
   >>> between = section[section["x"].between(10, 50) & (section["depth"] < 13)]
   >>> layers = between.groupby("depth")["conductivity"].median()
   >>> fast = float(layers.max())
   >>> print(f"best layer {fast:.0e} m/s, at {layers.idxmax():.1f} m; true 3e-04")
   best layer 5e-04 m/s, at 6.5 m; true 3e-04

The best layer is where it should be, and its value is a little too high, which is the careful side.

.. figure:: /images/examples/latrine_section.png
   :alt: Hydraulic conductivity between the latrine and the well, with a fast layer between 3 and 9 m.
   :align: center
   :width: 100%

   The hydraulic conductivity between the two places. The arrow is the way of the water in the fast layer.

From the permeability to days
-----------------------------

Water moves with the speed :math:`v = K i / n`, where :math:`i` is the slope of the water level and :math:`n` the part of the ground where the water really moves. The
level falls by 0.30 m from the latrine to the well, and a sand has about 0.20 for :math:`n`:

.. code-block:: pycon

   >>> slope, moving = 0.30 / 40, 0.20
   >>> def days(conductivity, distance=40):
   ...     return distance * moving / (conductivity * slope) / 86400
   >>> print(f"{days(fast):.0f} days in the best layer, {days(3e-4):.0f} with the true value")
   26 days in the best layer, 41 with the true value

This is less than 50 days, so the place is not safe. Now do what is often done: pump the whole borehole, and take one mean value for all the layers.

.. code-block:: pycon

   >>> depths = layers.index.to_numpy()
   >>> edges = [0.0]
   >>> for middle in depths:
   ...     edges.append(2 * middle - edges[-1])
   >>> mean = float(np.average(layers, weights=np.diff(edges)))
   >>> print(f"{days(mean):.0f} days with the mean value")
   70 days with the mean value

The mean value says that the place is safe. It mixes the sand with layers where the water almost does not move, and the germs take the sand. This is the
mistake that the study avoids.

.. figure:: /images/examples/latrine_days.png
   :alt: Days for 40 m in each layer, on a logarithmic scale, with the rule of 50 days.
   :align: center
   :width: 80%

   The days for 40 m at each depth. The dotted line is the answer of the mean value.

Distance that is safe
---------------------

Turn the question around, and ask for the distance of 50 days in the best layer:

.. code-block:: pycon

   >>> safe = 50 / days(fast, distance=1)
   >>> print(f"{safe:.0f} m, true {50 / days(3e-4, distance=1):.0f} m")
   78 m, true 49 m

.. figure:: /images/examples/latrine_distance.png
   :alt: Days against distance for the best layer and for the mean value.
   :align: center
   :width: 80%

   The days against the distance. The best layer decides, not the mean.

Decision
--------

Do not build the latrine here. Put it on the other side of the well, where the water leaves, or choose one with a closed tank. If no other place exists, the
distance must be the safe one above, and the water of the well must be tested for *E. coli* several times a year.

.. warning::

   A pump that works all day makes the slope steeper near the well, and the days fewer. Nitrate does not die as germs do: the rule of 50 days says nothing about
   it. In fractured rock, water can go much faster than in a sand, and this calculation does not hold.

:ref:`guide-between-boreholes` explains the section, and :ref:`example-nitrate` shows how to check that new latrines help.

.. code-dropdown:: /../scripts/generate_example_latrine_and_well.py
   :language: python
   :title: View the script of the figures on this page
