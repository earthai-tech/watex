.. _example-campaign:

Plan of a field campaign
========================

A team has one day for a line of 32 electrodes, and looks for a fracture zone 10 m wide. Three
arrays are possible. This study tests them on the computer, on several grounds, and keeps the one that finds the fracture and
costs the least time.

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plans = {
   ...     "Wenner": wx.make_survey("wenner", n_electrodes=32, dipoles=range(1, 11)),
   ...     "dipole-dipole": wx.make_survey("dipole_dipole", n_electrodes=32),
   ...     "short dipoles": wx.make_survey("dipole_dipole", n_electrodes=32, dipoles=[1]),
   ... }

.. figure:: /images/examples/campaign_points.png
   :alt: Places of the measurements of three arrays under the line.
   :align: center
   :width: 90%

   The place of each measurement under the line. Wenner and the long list go deep, and the short
   dipoles stay above 10 m, where the fracture begins.

Test on several grounds
-----------------------

One simulation can be lucky. So draw six places at random for the fracture, measure each ground, and
note the distance between the true place and the most conductive one of the section:

.. code-block:: pycon

   >>> places = np.random.default_rng(0).uniform(40, 115, 6).round()
   >>> def distances(plan, noise):
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     found = []
   ...     for seed, x in enumerate(places):
   ...         rho = mesh.fill(800)
   ...         rho[mesh.box(depth=(0, 4))] = 150
   ...         rho[mesh.box(x=(x - 5, x + 5), depth=(4, 40))] = 80
   ...         ground = wx.Ground2D(mesh, rho)
   ...         line = ground.simulate(plan, noise=noise, random_state=seed)
   ...         table = wx.ERT(error=noise).fit(line).section_
   ...         table = table[table["depth"].between(6, 16) & table["x"].between(20, 135)]
   ...         best = table.groupby("x")["resistivity"].median().idxmin()
   ...         found.append(abs(float(best) - x))
   ...     return np.array(found)

Compare them on a quiet place, with 3 percent of error, and on a noisy one, with 10 percent. The fracture
is found when the drill would enter it, which means less than 5 m from its middle:

.. code-block:: pycon

   >>> results = {}
   >>> for name, plan in plans.items():
   ...     results[name] = [distances(plan, noise) for noise in (0.03, 0.1)]
   ...     quiet, noisy = [int((d < 5).sum()) for d in results[name]]
   ...     n = len(plan.to_frame())
   ...     print(f"{name:13} {n} measurements, found {quiet}/6, then {noisy}/6")
   Wenner        155 measurements, found 6/6, then 3/6
   dipole-dipole 378 measurements, found 6/6, then 6/6
   short dipoles 159 measurements, found 6/6, then 6/6

On the quiet place the three arrays are equal, and nothing justifies the longest one. With more noise,
Wenner loses half of the fractures. The short dipoles keep them all, with less than half of the measurements of the
long list.

.. figure:: /images/examples/campaign_plan.png
   :alt: Distance to the fracture for three arrays, on a quiet and on a noisy place.
   :align: center
   :width: 90%

   Each point is one simulated ground. Below the dashed line, the borehole enters the fracture.

Strength of the signal
----------------------

This comparison gives the same error to all the arrays, and the field does not. Dipoles far from each other measure a very
small voltage. See the weakest one of each array over a rock of 800 ohm.m, with a current of 200 mA:

.. code-block:: pycon

   >>> for name, plan in plans.items():
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     line = wx.Ground2D(mesh, mesh.fill(800)).simulate(plan, noise=0, random_state=0)
   ...     weakest = line.to_frame()["resistance"].abs().min() * 200
   ...     print(f"{name:13} {weakest:.1f} mV")
   Wenner        509.3 mV
   dipole-dipole 10.1 mV
   short dipoles 30.3 mV

Suppose that the noise of the place is 1 mV. The weakest measurement then has an error of 10 percent with the dipole-dipole
array, 3 percent with the short dipoles, and much less than 1 percent with Wenner. A voltage is proportional to the resistivity, so in a
clay of 80 ohm.m these errors are ten times larger: 100, 33 and 2 percent. There, only Wenner still measures the whole list.

.. figure:: /images/examples/campaign_voltages.png
   :alt: Part of the measurements above each voltage, for three arrays over clay.
   :align: center
   :width: 85%

   The same over clay. At the left of the dashed line, the error is more than 10 percent: about half
   of the measurements with both dipole arrays, and none with Wenner.

Decision
--------

- Far from any power line, use the short dipoles, and give the time that is saved to a second line.
- Near a town, or on a conductive ground, measure ten points of each array first, and compare their errors. If many dipoles
  are above 10 percent, take Wenner.

.. warning::

   Six grounds are enough to refuse an array, not to give a precise chance. The ground of the simulation is also simpler
   than the real one. Change the width, the depth and the resistivities to what you expect.

:ref:`guide-survey-design` explains the simulation, and :ref:`guide-survey-limits` the depth where a target is lost.

.. code-dropdown:: /../scripts/generate_example_plan_a_campaign.py
   :language: python
   :title: View the script of the figures on this page
