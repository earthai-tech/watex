.. _guide-surrogate:

Fast copy of a slow simulator
=============================

The solvers of WATex answer in less than a second. A flow model in 3D, or another program,
can take minutes, and a question such as "how deep is the rock, and how sure is it?" needs
thousands of calculations. :class:`~watex.Surrogate` runs your simulator a few hundred
times, learns it, and answers in its place.

Connection of a simulator
-------------------------

The simulator is a function of a few parameters. Here it is an ERT line over a fracture
zone, 10 m wide, under a layer of soil. We ask for the depth of the rock, the place of the
zone and its resistivity:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=16, spacing=5,
   ...     separations=[1, 2, 3, 4],
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> place = mesh.centers
   >>> thick = np.repeat(np.diff(mesh.depth), mesh.shape[1])
   >>> def line(rock, x, zone_rho):
   ...     under = np.clip((place["depth"] - rock) / thick + 0.5, 0, 1)
   ...     ground = 80 * (1500 / 80) ** under.to_numpy()
   ...     beside = (place["x"] - x).abs().to_numpy()
   ...     zone = np.clip((5 - beside) / 1.25 + 0.5, 0, 1)
   ...     zone = zone * (place["depth"] > rock).to_numpy()
   ...     ground = ground ** (1 - zone) * zone_rho**zone
   ...     return wx.Ground2D(mesh, ground).response(plan)
   >>> fast = wx.Surrogate(
   ...     {"rock": (2, 10), "x": (15, 60), "zone_rho": (40, 600)},
   ...     n_simulations=60,
   ...     random_state=0,
   ... ).fit(line)

The results must change little by little with the parameters. That is why a cell that the
limit crosses gets a value between the two sides, instead of jumping from one to the other.

Three parameters need few simulations. With more parameters, keep the usual 300.

``error_`` is the usual error of the copy, on simulations that it did not learn. Look at it
first:

.. code-block:: pycon

   >>> fast.error_ < 0.08
   True

``predict`` then gives the results for any values inside the limits.

Parameters that explain a measurement
-------------------------------------

``match`` searches with the copy. It then runs the simulator again around the answer, learns
these results too, and stops when the error of the copy is much smaller than that of the
data:

.. code-block:: pycon

   >>> noise = np.random.default_rng(0).normal(0, 0.03, len(plan))
   >>> measured = line(rock=5, x=42, zone_rho=120) * np.exp(noise)
   >>> found = fast.match(measured, error=0.03)
   >>> found.attrs["misfit"] < 1.2
   True
   >>> truth = np.array([5, 42, 120])
   >>> bool(((found["low"] < truth * 1.05) & (found["high"] > truth * 0.95)).all())
   True

.. figure:: /images/user_guide/surrogate.png
   :alt: The copy against the simulator, and the chance of the zone on a section.
   :align: center
   :width: 95%

   Left: the copy against the simulator. Right: the chance of the zone at each place, from
   the ``samples`` of the answer.

Each row has the interval that holds the true value 9 times out of 10. It is right only if
the ground is like your simulator: here, one zone in a uniform rock. A ``misfit`` far above 1
says that it is not.

Reliability of the copy
-----------------------

- On 36 simulated soundings of three layers, the intervals were the same as those of a
  search with the exact calculation. Both held 97 percent of the true values.
- On 7 lines over a fracture zone, with 4 parameters, 26 of the 28 true values were in their
  intervals.
- With 8 parameters the copy needs many more simulations. Fix those that you know.

Comparison with deep learning
-----------------------------

Neural networks need thousands of examples. A slow simulator gives a few hundred, and
Gaussian processes learn more from them. We compared the two on simulations that they did not
learn. The table gives the usual error:

.. list-table::
   :header-rows: 1

   * - Simulator
     - Simulations
     - Best neural network
     - Gaussian process
   * - Sounding, 5 parameters
     - 512
     - 3.4%
     - 0.6%
   * - ERT line, 8 parameters
     - 512
     - 20%
     - 13.5%

So WATex needs no deep learning library.

.. code-dropdown:: /../scripts/generate_user_guide_surrogate.py
   :language: python
   :title: View the script of the figure on this page
