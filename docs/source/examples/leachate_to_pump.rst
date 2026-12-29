.. _example-leachate:

Leachate to pump from a landfill
================================

The slope of an old landfill is wet, and the owner wants to pump the leachate before it reaches the river. Three questions decide the budget: where to put the well, how much liquid can come out, and how many days the pump must run.
This study joins the resistivity, the polarization and the samples of two wells.

The landfill is simulated, so the right answer is known. The waste is 15 m thick, and a quarter of its volume is water that it keeps, as a sponge does. Between 60 and 100 m, from 7 m to the bottom, half of the volume is leachate. A clay at 130 m
conducts as well, but it is not polarized:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=30, spacing=6, dipoles=(1, 2)
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> water, polarized = mesh.fill(0.25), mesh.fill(10)
   >>> wet = mesh.box(x=(60, 100), depth=(7, 15))
   >>> water[wet], polarized[wet] = 0.50, 40
   >>> rho = 1.5 * 0.5 * water**-2.1 * (1 - polarized / 100)
   >>> clay = mesh.box(x=(130, 155), depth=(5, 12))
   >>> rho[clay], polarized[clay] = 4, 4
   >>> soil = mesh.box(depth=(15, 200))
   >>> rho[soil], polarized[soil] = 200, 3
   >>> ground = wx.Ground2D(mesh, rho, chargeability=polarized)
   >>> line = ground.simulate(plan, random_state=0)

Place of the well
-----------------

:class:`~watex.TargetSection` keeps the ground that is conductive **and** polarized. After ``explore``, it also gives the chance of each block, from many sections that explain the measurements:

.. code-block:: pycon

   >>> ip = wx.IP().fit(line).explore(20, random_state=0)
   >>> found = wx.TargetSection().fit(ip)
   >>> table = found.table_
   >>> sure = table[(table["chance"] > 0.9) & (table["depth"] < 15)]
   >>> print(f"from {sure['x'].min():.0f} to {sure['x'].max():.0f} m")
   from 58 to 100 m

.. figure:: /images/examples/leachate_place.png
   :alt: Resistivity, polarization and score. The clay is conductive only, and the leachate has both signs.
   :align: center
   :width: 100%

   The clay at 140 m is blue in the first section and absent from the last one. The dashed box is the simulated leachate, and the black lines are two wells.

The best place is the middle, at 80 m. The section can not see the bottom of the waste, and draws the leachate too deep. The first well gives this bottom: 15 m.

Water in this zone
------------------

The conductivity of the leachate gives 0.4 to 0.7 ohm.m. :class:`~watex.WaterContent` turns the resistivity into water, first without a sample:

.. code-block:: pycon

   >>> zone = {"x": (58, 100), "depth": (7, 15)}
   >>> first = wx.WaterContent((0.4, 0.7), random_state=0).fit(ip)
   >>> first.zone(**zone).loc["mean"].round(2)
   low       0.24
   median    0.43
   high      0.56
   Name: mean, dtype: float64

This range is too wide for a budget. At its low end, there is nothing to pump. So a well is drilled at 80 m and another one at 30 m, outside of the leachate, and the laboratory measures the water of eight samples:

.. code-block:: pycon

   >>> samples = pd.DataFrame(
   ...     {
   ...         "site": ["W1"] * 4 + ["W2"] * 4,
   ...         "x": [80] * 4 + [30] * 4,
   ...         "depth": [3, 9, 11, 13, 3, 6, 9, 12],
   ...         "water_content": [
   ...             0.24, 0.47, 0.52, 0.50, 0.26, 0.23, 0.27, 0.25,
   ...         ],
   ...     }
   ... )
   >>> second = wx.WaterContent((0.4, 0.7), random_state=0)
   >>> second = second.fit(ip, samples=samples)
   >>> mean = second.zone(**zone).loc["mean"]
   >>> mean.round(2)
   low       0.35
   median    0.44
   high      0.50
   Name: mean, dtype: float64

.. figure:: /images/examples/leachate_water.png
   :alt: Range of the water content before and after the samples. The second one is half as wide.
   :align: center
   :width: 80%

   The mean water of the leachate zone, with its range. The samples make the range half as wide.

Liquid that comes out
---------------------

A pump does not take all this water. The waste keeps a part of it, which is what the dry well W2 shows: 0.25. The rest is free. The zone is 42 m long and 8 m thick, and a second line, across this one, says that it is 50 m wide:

.. code-block:: pycon

   >>> free = (mean - 0.25) * 42 * 8 * 50
   >>> free.round(-2).astype(int)
   low       1700
   median    3100
   high      4200
   Name: mean, dtype: int64
   >>> (free / (1.5 * 24)).round(-1).astype(int)
   low        50
   median     90
   high      120
   Name: mean, dtype: int64

The first table is in cubic metres. The second one is the number of days with a pump at 1.5 m3/h, day and night. The simulated landfill has 4000 m3 of free leachate, which is near the high end: a section is smooth, and makes a wet zone
less wet than it is.

.. figure:: /images/examples/leachate_days.png
   :alt: Days of pumping against the flow of the well, with a range.
   :align: center
   :width: 80%

   The days of pumping for other flows. With less than 1 m3/h, a second well is needed.

Decision
--------

1. Keep W1, at 80 m, as the pumping well, with its screen from 7 to 15 m.
2. Prepare a tank or a treatment for up to 4000 m3, and rent the pump for four months.
3. Do not drill at 140 m: this conductive place is clay.
4. Measure the line again after one month. If the zone is not smaller, new water enters, and the rain must be stopped first.

.. warning::

   One well does not empty a zone of 40 m, and the flow falls with time, so these days are the shortest ones. The real landfill of :ref:`guide-water-content-real` gave a wider range than this one. Leachate and its gas are dangerous:
   leave the drilling to a company that knows them.

:ref:`guide-target` explains the search for leachate, :ref:`guide-water-content` the water content, and :ref:`guide-monitoring-landfill` the lines of the next months.

.. code-dropdown:: /../scripts/generate_example_leachate_to_pump.py
   :language: python
   :title: View the script of the figures on this page
