.. _guide-between-boreholes-plan:

Hydraulic section: Plan of the tests
====================================

A test in a short interval needs packers, a pump and hours of work. This page compares several plans on the computer, to know how many
boreholes and how many intervals are worth paying for. All the data are simulated, so the right answer is known.

Ground and plans
----------------

The ground is the one of :ref:`guide-between-boreholes`: a permeable sand between 3 and 9 m, cut by clay after 30 m. An ERT line
passes by the boreholes:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> survey = wx.make_survey("dipole_dipole", n_electrodes=25, spacing=2.5)
   >>> mesh = wx.Mesh2D.from_survey(survey)
   >>> def conductivity(x, depth):
   ...     k = np.where(x > 30, 5e-5, 3e-4)
   ...     k = np.where(depth < 3, 3e-5, k)
   ...     return np.where(depth > 9, 1e-5, k)
   >>> k = conductivity(mesh.centers["x"], mesh.centers["depth"])
   >>> line = wx.Ground2D(mesh, 100 * (k / 1e-4) ** 0.4).simulate(survey, random_state=0)
   >>> ert = wx.ERT().fit(line)

A plan is a list of boreholes and a list of depths. Each interval is pumped once:

.. code-block:: pycon

   >>> five, three = (2.5, 5, 7.5, 10, 12.5), (2.5, 6, 11)
   >>> plans = {
   ...     "2 boreholes, 5 depths": ((17.5, 42.5), five),
   ...     "3 boreholes, 3 depths": ((17.5, 30, 42.5), three),
   ...     "3 boreholes, 5 depths": ((17.5, 30, 42.5), five),
   ...     "4 boreholes, 3 depths": ((17.5, 25, 35, 42.5), three),
   ... }

Error of each plan
------------------

Repeat each plan with three different errors of the drawdowns. The number is the usual factor between the section and the true ground, between
the boreholes: 1 is perfect, and 2 means twice too much or too little.

.. code-block:: pycon

   >>> def factor(xs, depths, seed):
   ...     places = [(x, depth) for x in xs for depth in depths]
   ...     tests = wx.simulate_flow_tests(mesh, k, places, random_state=seed)
   ...     water = wx.HydraulicSection().fit(tests, guide=ert)
   ...     zone = water.section_
   ...     zone = zone[zone["x"].between(18, 42) & zone["depth"].between(1, 13)]
   ...     true = conductivity(zone["x"], zone["depth"])
   ...     return float(np.exp(np.abs(np.log(zone["conductivity"] / true)).mean()))
   >>> for name, (xs, depths) in plans.items():
   ...     runs = [factor(xs, depths, seed) for seed in range(3)]
   ...     print(f"{name}: {len(xs) * len(depths)} tests, factor", *np.round(runs, 1))
   2 boreholes, 5 depths: 10 tests, factor 3.0 6.0 1.9
   3 boreholes, 3 depths: 9 tests, factor 1.8 1.8 1.7
   3 boreholes, 5 depths: 15 tests, factor 1.8 2.1 1.8
   4 boreholes, 3 depths: 12 tests, factor 1.6 1.5 1.6

.. figure:: /images/user_guide/hydraulic_plans.png
   :alt: The error factor of four plans, with the number of tests of each one.
   :align: center
   :width: 85%

   Each point is one simulation. The plans with a borehole in the middle are stable. With two boreholes, the result
   depends on luck.

- With two boreholes, the factor goes from 1.9 to 6. The same ground, with another small error, gives another section.
- A third borehole in the middle makes the result stable, even with fewer tests.
- With three boreholes, five depths are not better than three. The six more tests bring nothing here.
- A fourth borehole improves the result a little. Its cost is that of a drilling, so it is rarely the best choice.

Choice of the depths
--------------------

Three depths are enough only when each layer has one. Put them after the electrical section, never before: look at where the resistivity
changes, and place one interval in each layer.

.. code-block:: pycon

   >>> table = ert.section_
   >>> column = table[table["x"].between(16, 20)]
   >>> column.groupby("depth")["resistivity"].median().round().loc[1:14]
   depth
   1.078020      61.0
   2.014768      73.0
   3.189825      95.0
   4.663817     124.0
   6.512792     136.0
   8.832146     117.0
   11.741544     85.0
   Name: resistivity, dtype: float64

The resistivity is high in the middle of the column and lower above and below, so three layers and three intervals. A missing layer cannot come
back later: the section gives it the value of its neighbours.

Drawdown to measure
-------------------

A drawdown smaller than the precision of the sensor is lost. Look at the smallest ones before you rent a pump:

.. code-block:: pycon

   >>> places = [(x, depth) for x in (17.5, 30, 42.5) for depth in three]
   >>> tests = wx.simulate_flow_tests(mesh, k, places, flow=1, random_state=0)
   >>> print(f"from {100 * tests['drawdown'].min():.1f} to {100 * tests['drawdown'].max():.1f} cm")
   from 6.5 to 10.9 cm

A pressure sensor sees 1 mm to 1 cm. The drawdown is proportional to the flow, so pump twice as much if the smallest one is too near to the limit of
your sensor.

Order of the work
-----------------

1. Measure the ERT line, or :ref:`IP <guide-ip>` where the water can be salty.
2. Draw a simple ground from it, and run this page with your own boreholes.
3. Drill the two ends first, then the middle.
4. Compare the cuttings with the section: they say which layer is the permeable one.
5. Test the intervals, one in each layer.

.. warning::

   The answer depends on the ground of the simulation. A ground with thin layers needs more depths, and a wide distance between
   boreholes gives smaller drawdowns. Keep the method of this page, not its numbers.

.. code-dropdown:: /../scripts/generate_user_guide_between_boreholes_plan.py
   :language: python
   :title: View the script of the figure on this page
