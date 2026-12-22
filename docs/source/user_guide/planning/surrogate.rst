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

Equation of the method
----------------------

A simulation gives many numbers that change together, such as the points of one curve. The
copy finds the few shapes :math:`\phi_k` that build all the simulations, and learns how the
part :math:`a_k` of each shape depends on the parameters :math:`\theta`:

.. math::
   :label: eq-surrogate

   \log d(\theta) \approx \bar{d} + \sum_{k=1}^{K} a_k(\theta)\, \phi_k

Each :math:`a_k` is a :term:`Gaussian process`: between two simulations, it gives a value
close to both, and the distance that counts as close is learned for each parameter. When
some results are zero or negative, the logarithm is left out and ``error_`` is in the unit of
the results. The method is that of Higdon and others (2008).

Number of simulations
---------------------

A sounding over soil, clay and rock has five parameters. We learn it with more and more
simulations:

.. code-block:: pycon

   >>> from watex.forward import LayeredEarth
   >>> ab2 = np.geomspace(2, 150, 14)
   >>> def sounding(top, clay, rock, h1, h2):
   ...     ground = LayeredEarth([top, clay, rock], [h1, h2])
   ...     return ground.response(ab2)
   >>> limits = {
   ...     "top": (50, 500),
   ...     "clay": (5, 100),
   ...     "rock": (300, 5000),
   ...     "h1": (1, 10),
   ...     "h2": (3, 40),
   ... }
   >>> errors = [
   ...     wx.Surrogate(limits, n_simulations=n, random_state=0)
   ...     .fit(sounding)
   ...     .error_
   ...     for n in (50, 100, 200, 400)
   ... ]
   >>> errors[0] > 0.05, errors[-1] < 0.02
   (True, True)

The error goes from about 9 percent with 50 simulations to 1 percent with 400:

.. figure:: /images/user_guide/surrogate_simulations.png
   :alt: Error of the copy against the number of simulations, and curves of the copy and of the simulator.
   :align: center
   :width: 95%

   Left: the error falls when the simulations grow, for ten random choices of the simulations.
   Right: three curves that the copy did not learn.

Begin with 20 simulations for each parameter. If ``error_`` is more than the error of your
data, double them. ``match`` adds its own simulations around the answer, so the first
ones do not have to be perfect.

Several answers for one measurement
-----------------------------------

A thin conductive clay and a thick one that is less conductive give the same curve.
``samples`` keeps all the grounds that explain the data, so the link between two parameters
can be seen:

.. code-block:: pycon

   >>> copy = wx.Surrogate(
   ...     limits, n_simulations=200, random_state=0
   ... ).fit(sounding)
   >>> noise = np.random.default_rng(1).normal(0, 0.03, len(ab2))
   >>> curve = sounding(150, 20, 2000, 3, 12) * np.exp(noise)
   >>> found = copy.match(curve, error=0.03)
   >>> samples = found.attrs["samples"]
   >>> ratio = samples["h2"] / samples["clay"]
   >>> def width(values):
   ...     low, high = np.quantile(values, [0.05, 0.95])
   ...     return high / low
   >>> bool(width(samples["h2"]) > 2), bool(width(ratio) < 1.2)
   (True, True)

.. figure:: /images/user_guide/surrogate_answers.png
   :alt: Thickness against resistivity of the clay for all the answers, and their curves on the data.
   :align: center
   :width: 95%

   Left: each point is a ground that explains the curve. Right: the curves of these grounds, on the data.

The thickness of the clay alone is known within a factor of more than two, but the thickness
divided by the resistivity is known well. A borehole that gives one of them gives the other.

Warnings of the copy
--------------------

A copy knows nothing outside of its limits, and says so:

.. code-block:: pycon

   >>> import warnings
   >>> with warnings.catch_warnings(record=True) as log:
   ...     warnings.simplefilter("always")
   ...     values = copy.predict(
   ...         {"top": 20, "clay": 20, "rock": 900, "h1": 2, "h2": 9}
   ...     )
   >>> print(log[-1].message)
   Some values of top are outside of the limits that were learned. The results there can be very wrong.

``match`` warns when no ground inside the limits explains the data. Here the soil is ten
times more resistive than the highest limit:

.. code-block:: pycon

   >>> other = sounding(5000, 20, 2000, 3, 12)
   >>> with warnings.catch_warnings(record=True) as log:
   ...     warnings.simplefilter("always")
   ...     bad = copy.match(other, error=0.03)
   >>> print(str(log[-1].message).split(". ")[1])
   Give wider limits, more rounds, or a larger error

Give wider limits, or a simulator with one more layer, before you read the intervals.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Option
     - Default
     - When to change it
   * - ``limits``
     - needed
     - Wide enough to hold the truth, but not more: a narrow range is learned better
   * - ``n_simulations``
     - 300
     - Fewer for 2 or 3 parameters, more when ``error_`` is too large. At least 10 for each parameter
   * - ``n_jobs``
     - one at a time
     - ``-1`` to use all the processors
   * - ``random_state``
     - none
     - A number, to find the same result again
   * - ``match(error=)``
     - 0.05
     - The error of your data: one value, or one for each measurement
   * - ``match(max_rounds=)``
     - 5
     - Fewer when each simulation takes minutes
   * - ``match(n_new=)``
     - 60
     - The number of processors, or a multiple, for a very slow simulator

Complete script for your data
-----------------------------

This script learns a simulator, checks it, reads a measurement and saves the answers and
three figures: ``python study_surrogate.py curve.csv``. Change its function ``simulate`` and
its ``LIMITS`` for your own program. Without a file, it uses a simulated sounding.

.. code-dropdown:: /../scripts/study_surrogate.py
   :language: python
   :title: View the script: study_surrogate.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   surrogate_program

.. code-dropdown:: /../scripts/generate_user_guide_surrogate.py
   :language: python
   :title: View the script of the figure on this page
