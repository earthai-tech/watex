.. _guide-volume-boreholes:

3D ERT: Boreholes, water and tanks
==================================

Electrodes are not always on dry ground. They can be down some boreholes, on the bottom of a lake, or in the tank of a laboratory. The current then flows in another way, and
:class:`~watex.ERT3D` has to know it.

Electrodes in boreholes
-----------------------

.. figure:: /images/user_guide/volume_boreholes.png
   :alt: Three maps between four boreholes, at 2, 4.2 and 6.4 m depth.
   :align: center
   :width: 100%

   Ground between four boreholes, 5 m apart, from 753 public measurements. The dots are the boreholes. The misfit is 3.1 %.

.. code-block:: python

   site = wx.read_ert3d("crosshole3d.dat")
   model = wx.ERT3D().fit(site)
   model.block_.plot_depths([2, 4, 6.4], electrodes=site.points)

In a table, the depth of an electrode under the ground is in the columns ``a_depth`` to ``n_depth``. You can mix boreholes with electrodes on the ground. The data are ``crosshole3d.dat`` of the
`example data of pyGIMLi <https://github.com/gimli-org/example-data>`__ (CC BY 4.0). Nothing is published on what these boreholes found, so this shows that the measurements are explained, not that the ground is right.

Metal casings
-------------

The casing of an old well can be an electrode. The current leaves it over all its length, so it goes deeper than from the surface. Give its length:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_site_survey(rows=4, columns=8, spacing=5)
   >>> wells = plan.with_casings({0: 20.0, 31: 15.0})
   >>> wells.casing[[0, 1, 31]]
   array([20.,  0., 15.])

Under water
-----------

.. figure:: /images/user_guide/volume_lake.png
   :alt: Two maps at 5 m depth. With the water, a conductive body is inside of its true limits. Without it, all the ground is conductive.
   :align: center
   :width: 100%

   Simulated clay of 20 ohm.m in a ground of 150 ohm.m, 5 m under the bottom of a lake. The water is 3 m deep and has 25 ohm.m. Without the water, all the ground becomes too conductive, and the misfit does
   not warn you: 2.7 and 3.0 %.

.. code-block:: pycon

   >>> lake = plan.with_water(25, depth=3)
   >>> lake.water.level
   3.0

Over a bottom that is not flat, the topography is that of the bottom, and you give the ``level`` of the water in place of its depth. Electrodes above it are on dry ground. Measure the resistivity of
the water: see :ref:`guide-ert-water` for what a wrong value does.

When the electrodes float, they are on the surface. The water is then a known zone, down to the depth that you measured:

.. code-block:: pycon

   >>> water = wx.KnownVolume(25, depth=(0, 3), error=0.03, sharp=True)
   >>> settings = wx.VolumeSettings(zones=[water])

Tanks and columns
-----------------

The walls of a tank stop the current, which changes the voltages much. Say where they are:

.. code-block:: pycon

   >>> small = wx.make_site_survey(rows=6, columns=8, spacing=0.1)
   >>> tank = small.with_tank((-0.15, 0.85), (-0.15, 0.65), 0.4)
   >>> brick = wx.KnownVolume(
   ...     200, easting=(0.2, 0.5), northing=(0.1, 0.4), depth=(0.08, 0.25)
   ... )
   >>> sand = wx.Ground3D(20, zones=[brick])
   >>> site = sand.simulate(tank, noise=0.01, random_state=0)
   >>> model = wx.ERT3D(error=0.01).fit(site)
   >>> inside = model.block_.at(0.35, 0.25)["resistivity"]
   >>> bool(inside.max() > 60)
   True

What it does not do
-------------------

- Tanks, casings and water in 3D were tested on calculated grounds only.
- The hole itself, with its water or its filling, is not counted.
- A tank is a box with a flat surface. Near its walls, or under water, ``cells=3`` of :class:`~watex.VolumeSettings` is more exact and slower.
- Casings are taken as perfect conductors, in good contact with the ground over all their length.

.. code-dropdown:: /../scripts/check_real_sites.py
   :language: python
   :title: View the script of the real boreholes

.. code-dropdown:: /../scripts/generate_user_guide_volume_sites.py
   :language: python
   :title: View the script of the simulated lake
