.. _example-waste:

Buried waste to dig out
=======================

A school will be built on a field where people buried waste thirty years ago. Nobody remembers the limits of the pit. The company that takes the waste away asks for a volume, because it is paid for each truck. This study
measures a small grid, finds the pit in 3D, and gives a number of trucks with its range.

The field is simulated: a soil of 150 ohm.m, with a pit of 16 by 12 m, from 0.5 to 5 m deep, full of waste at 15 ohm.m. Its true volume is 864 m3. The grid has 6 rows of 12 electrodes and covers 44 by 30 m:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_site_survey(rows=6, columns=12, spacing=4, row_spacing=6)
   >>> plan
   SiteSurvey(1020 measurements, 72 electrodes, 44 x 30 m)
   >>> waste = wx.KnownVolume(
   ...     15, easting=(14, 30), northing=(9, 21), depth=(0.5, 5)
   ... )
   >>> ground = wx.Ground3D(150, zones=[waste])
   >>> site = ground.simulate(plan, random_state=0)

Pit in 3D
---------

One inversion takes all the measurements, along the rows, along the columns and between the rows:

.. code-block:: pycon

   >>> block = wx.ERT3D().fit(site).block_
   >>> inside = block.at(22, 15)["resistivity"].min()
   >>> outside = block.at(4, 4)["resistivity"].median()
   >>> print(f"{inside:.0f} ohm.m inside, {outside:.0f} outside")
   15 ohm.m inside, 156 outside

.. figure:: /images/examples/waste_maps.png
   :alt: Three maps of the resistivity. The pit is clear at 1 and 4 m and absent at 7 m.
   :align: center
   :width: 100%

   The ground at three depths. The dashed frame is the simulated pit, and the dots are the electrodes.

The pit is clear at 1 and 4 m, and it has ended at 7 m. The small spots outside of the frame at 4 and 7 m are not waste: they come from the noise and from the edge of the pit, where the resistivity changes fast.

Volume and trucks
-----------------

Where does the waste stop? A fair limit is the middle, in logarithm, between the two values, so 49 ohm.m here:

.. code-block:: pycon

   >>> limit = round((inside * outside) ** 0.5)
   >>> pit = wx.TargetBodies(resistivity=(None, limit)).fit(block)
   >>> print(limit, pit.n_bodies_)
   49 1
   >>> pit.bodies_[["volume", "volume_low", "volume_high"]].round(-1)
         volume  volume_low  volume_high
   body
   1     1010.0       740.0       1480.0

.. figure:: /images/examples/waste_body.png
   :alt: The pit in 3D, one body under the lines.
   :align: center
   :width: 90%

   The body that the limit gives, with the best place for a first trial pit.

The estimate is 17 percent over the true volume, and the range holds it. Waste takes more room once it is dug out, about 30 percent, and a truck carries 12 m3:

.. code-block:: pycon

   >>> volumes = pit.volume_low_, pit.volume_, pit.volume_high_
   >>> [round(volume * 1.3 / 12, -1) for volume in volumes]
   [80.0, 110.0, 160.0]

.. figure:: /images/examples/waste_limits.png
   :alt: Volume for five limits of the resistivity, from 650 to 1400 m3.
   :align: center
   :width: 80%

   The volume and its range for five limits. The dashed line is the true volume.

The limit matters more than anything else. From 30 to 75 ohm.m, the volume doubles. So before you sign for a volume, check the limit in the ground.

Decision
--------

1. Dig four small trial pits with a machine: one in the middle, to see the waste and its bottom, and three across the limits of the map, where the resistivity passes the limit.
2. Sign a price for each truck, with about 110 trucks in the budget and up to 160 in reserve. Do not sign one price for the whole work.
3. Keep a strip of 5 m around the pit without a building until the excavation is over.
4. When the hole is open, sample its walls and its bottom. The measurements do not say if the soil is polluted.

.. warning::

   Old waste can hold metal drums, gas or asbestos. The resistivity does not name them. A place with a very high chargeability or a strong magnetic signal needs more care before a machine digs there.

:ref:`guide-volume-sites` explains the grids, and :ref:`guide-block` the bodies. For a sand or a rock to sell, see :ref:`guide-quarry`.

.. code-dropdown:: /../scripts/generate_example_waste_to_dig_out.py
   :language: python
   :title: View the script of the figures on this page
