.. _example-leak:

Leak of a small dam
===================

The lake of a village loses water, and nobody sees where it goes. A dam of earth can hide
two wet places: one that holds water, and one through which water runs. ERT sees both.
The self-potential reacts to the movement only, and this study joins the two on the crest of the dam.

The ground is simulated, so the right answer is known. The dam is 9 m of clayey earth of 60 ohm.m on a
rock of 500 ohm.m. An old repair with wet clay, between 20 and 30 m, is harmless. The leak is at the
contact with the rock, between 75 and 82 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from watex.forward import source_response
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=40, spacing=3)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(500)
   >>> rho[mesh.box(depth=(0, 9))] = 60
   >>> repair = mesh.box(x=(20, 30), depth=(1, 5))
   >>> leak = mesh.box(x=(75, 82), depth=(5, 9))
   >>> rho[repair | leak] = 25
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

Places that are wet
-------------------

.. code-block:: pycon

   >>> ert = wx.ERT().fit(line)
   >>> section = ert.section_
   >>> places = {
   ...     "repair": ((20, 30), (1, 5)),
   ...     "leak": ((75, 82), (5, 9)),
   ...     "dam": ((40, 65), (1, 9)),
   ... }
   >>> for name, (x, depth) in places.items():
   ...     part = section["x"].between(*x) & section["depth"].between(*depth)
   ...     print(f"{name}: {section['resistivity'][part].median():.0f} ohm.m")
   repair: 28 ohm.m
   leak: 50 ohm.m
   dam: 61 ohm.m

The repair is the clearest place of the section. The leak is smaller and deeper, so it looks weaker, and a little
above its true depth. With this section alone, a team would dig at 25 m first.

.. figure:: /images/examples/dam_wet_places.png
   :alt: Resistivity of the repair, the leak and the dam, simulated and found.
   :align: center
   :width: 85%

   The two wet places have the same true resistivity. ERT finds the repair, near the surface, almost
   exactly, and gives twice the true value for the leak, which is small and deep.

Place where the water moves
---------------------------

Walk the same line with two electrodes and a voltmeter. Here the water enters the leak, which makes a
negative voltage above it. The simulation adds 1 mV of noise, and the first station is the zero, as in the field:

.. code-block:: pycon

   >>> stations = np.arange(0, 118, 3.0)
   >>> voltage = -0.3 * source_response(mesh, rho, stations)[:, leak].mean(axis=1)
   >>> voltage += np.random.default_rng(0).normal(0, 1, stations.size)
   >>> voltage -= voltage[0]
   >>> profile = pd.DataFrame({"station": stations, "potential": voltage})
   >>> flow = wx.SPSection().fit(profile, resistivity=ert)
   >>> flow.zones_.round(1)
       water     x  depth  current
   0  leaves  78.9   12.1     -0.4

The strongest point is within 1 m of the middle of the leak, and nothing appears at the repair, where the
water does not move. The depth is 5 m too large: with this method, trust the place
more than the depth.

.. figure:: /images/examples/dam_leak.png
   :alt: The self-potential along the dam, over its resistivity section.
   :align: center
   :width: 100%

   Top: the voltage on the crest, lowest above the leak. Bottom: the resistivity. The dashed boxes are the
   simulated repair and leak.

.. figure:: /images/examples/dam_flow.png
   :alt: Measured and calculated self-potential, and the section of the current sources.
   :align: center
   :width: 100%

   Top: the voltage, measured and calculated. Bottom: the sources of current. The triangle is the
   place where the water leaves, and nothing special shows between 20 and 30 m.

Decision
--------

Dig, or inject clay, at 79 m and not at 25 m. The two methods answer two questions: the resistivity
says where the ground is wet or clayey, and the self-potential says where the water goes.

.. warning::

   A metal pipe through the dam makes a voltage of the same size, and the level of the lake
   changes it. Note the pipes, and measure twice: with a high and with a low lake. A true leak
   gives a stronger voltage when the lake is high.

   WATex helps to find the place. The safety of a dam is the decision of an engineer who has seen it.

:ref:`guide-self-potential` explains the method, and :ref:`guide-sp-resistivity` why the section matters.

.. code-dropdown:: /../scripts/generate_example_leak_of_a_dam.py
   :language: python
   :title: View the script of the figures on this page
