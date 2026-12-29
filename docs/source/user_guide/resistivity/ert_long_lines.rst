.. _guide-ert-long-lines:

ERT: Join the parts of a long line
==================================

A long line is often measured in parts: a few cables move along it, and each part has its own file. :func:`~watex.join_surveys` puts them in one line, for one section:

.. code-block:: python

   line = wx.join_surveys(["part1.dat", "part2.dat", "part3.dat"], starts=[0, 120, 240])
   ert = wx.ERT(error="auto").fit(line)

Give in ``starts`` the distance of the **first electrode of each part** along the whole line. Leave it out if the files already have the distances of the whole line.

.. code-block:: pycon

   >>> import watex as wx
   >>> part = wx.make_survey("wenner", n_electrodes=24, spacing=5)
   >>> line = wx.join_surveys([part, part], starts=[0, 60])
   >>> line
   ElectricalSurvey(108 measurements, 36 electrodes from 0 to 175 m)

If a part was measured backwards, say so with ``reverse=[False, True, False]``. The place in ``starts`` is still that of its first electrode.

Read what was joined
--------------------

``line.log`` tells:

- how many measurements are in two parts, and how much they differ. A large difference is a sign of a bad contact, or of a wrong ``starts``;
- where no electrode covers the ground between two parts;
- which columns were left out, because not all the parts have them.

The topography of each part moves with it. If two parts do not have the same ground where they overlap, WATex refuses to join them and says where. The known zones and the
coordinates move too. :ref:`guide-ert-real-hills` shows two long lines with real data.

.. tip::

   Let the parts overlap by half of their length or more. Without it, the deep ground under the joints is not seen.

Time and memory
---------------

A dipole-dipole line, with 5 iterations, on a computer with 4 processor cores:

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Electrodes
     - Measurements
     - Time
     - Memory
   * - 200
     - 3402
     - 1 minute
     - 1.4 GB
   * - 300
     - 5202
     - 2.5 minutes
     - 2.7 GB

For a first look at a longer line, use wider blocks: ``wx.ERT(settings={"block_width": 1})``.

.. _guide-ert-export:

Write the section for another program
-------------------------------------

.. code-block:: python

   ert.save_section("line.grd")  # a grid for Surfer
   ert.save_section("line.xyz")  # a table, with one row for each block
   ert.save_section("conductivity.grd", value="conductivity")

- The **grid** has the distance and the elevation as axes, or minus the depth on flat ground. It is empty above the ground and outside of the measurements.
- The **table** (``.xyz``, ``.csv`` or ``.xlsx``) has the distance, the depth, the elevation, the resistivity (ohm.m), the conductivity (mS/m), and the coordinates if the survey has them.

To draw the conductivity in WATex, use ``ert.plot("conductivity")``. Where the resistivity is low, the conductivity is high, so the colors are the other way round.
