.. _example-water-or-clay:

Water or clay under a hill
==========================

A line of 48 electrodes crosses a hill and the small valley beside it. The team can pay
for one borehole. This study finds the conductive places with the resistivity, then
uses the polarization to reject the one that is only clay.

The ground is simulated, so the right answer is known. Under 5 m of weathered soil, a
hard rock of 700 ohm.m has a fracture zone at 69 m, and a pocket of clay
between 155 and 185 m. Both conduct the current about 15 times better than the rock:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> x = np.linspace(0, 235, 60)
   >>> hill = 8 * np.exp(-(((x - 70) / 55) ** 2))
   >>> valley = 3 * np.exp(-(((x - 190) / 40) ** 2))
   >>> surface = pd.DataFrame({"x": x, "elevation": hill - valley})
   >>> flat = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
   >>> plan = wx.ElectricalSurvey(flat.to_frame(), topography=surface)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho, m = mesh.fill(700), mesh.fill(4)
   >>> rho[mesh.box(depth=(0, 5))] = 180
   >>> rho[mesh.box(x=(62, 76), depth=(5, 45))] = 45
   >>> clay = mesh.box(x=(155, 185), depth=(4, 15))
   >>> rho[clay], m[clay] = 40, 70
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> line = ground.simulate(plan, noise=0.02, random_state=0)

``line`` is what an instrument would give. With a field file, the study starts here:
``wx.IP().fit("line.dat")`` reads the Res2dinv format, with the elevations.

.. code-block:: pycon

   >>> ip = wx.IP().fit(line)
   >>> print(ip.summary())
   Induced polarization
     misfit         2.915 %
     abs_error      2.371 %
     ip_misfit      0.4085
     n_data         666
     n_doubtful     6
     n_ip_doubtful  0
     n_iter         7

The resistivity explains the data within 3 percent, which is close to the 2 percent of
error in the simulation. The section can be trusted, so look at it:

.. figure:: /images/examples/hill_water_or_clay.png
   :alt: Two conductive zones in the resistivity, one of them in the chargeability.
   :align: center
   :width: 100%

   Resistivity (top) and chargeability (bottom) under the hill. Two places are
   conductive, and only the right one is polarized.

The upper view alone would send the drill to the right, where the conductive zone is
the largest. The lower one stops it: that zone gives back the charges that it stored,
as clay does. Compare the two places in numbers:

.. code-block:: pycon

   >>> section = ip.section_
   >>> deep = section["depth"].between(5, 14)
   >>> places = {"left": (62, 76), "right": (155, 185)}
   >>> columns = ["resistivity", "chargeability"]
   >>> table = {
   ...     name: section[deep & section["x"].between(*ends)][columns].median()
   ...     for name, ends in places.items()
   ... }
   >>> pd.DataFrame(table).T.round(0)
          resistivity  chargeability
   left          66.0            3.0
   right         48.0           60.0

.. figure:: /images/examples/hill_two_places.png
   :alt: Blocks of the ground by resistivity and chargeability. The clay is high, the fracture is low.
   :align: center
   :width: 85%

   Each point is a block between 5 and 14 m deep. The two places share the same
   resistivities, at the left. The chargeability separates them: the clay is above the
   dashed line of 10 mV/V, and the fracture is below.

The resistivities are of the same kind. The chargeabilities are not, and this is
the decision: drill on the left, at the most conductive block that is not polarized.

.. code-block:: pycon

   >>> clean = section[deep & (section["chargeability"] < 10)]
   >>> best = clean.loc[clean["resistivity"].idxmin()]
   >>> float(best["x"])
   68.75

The simulated fracture is between 62 and 76 m, so the borehole would meet it.

.. figure:: /images/examples/hill_with_depth.png
   :alt: Resistivity and chargeability with depth, in the fracture and in the clay.
   :align: center
   :width: 85%

   Median of the blocks at each depth. In the fracture, the resistivity stays low deep in
   the rock, and the chargeability never rises. The clay is a shallow pocket.

.. warning::

   On a real line, nobody gives you the answer. Fresh water in a fracture and salt
   water look the same here, and a fracture filled with clay is polarized too. A low
   chargeability removes one bad reason to be conductive, not all of them.

:ref:`guide-ip` explains the method, and :ref:`theory-polarization` the physics.

.. code-dropdown:: /../scripts/generate_example_water_or_clay.py
   :language: python
   :title: View the script of the figures on this page
