.. _guide-volume-sites:

3D ERT: Electrodes in all directions
====================================

Lines see the ground under them. When the current is in one line and the voltage in the next one, the survey also sees between them. :class:`~watex.ERT3D` takes such a survey as one
:class:`~watex.SiteSurvey`: electrodes on a grid, on a crooked path or anywhere on the map.

.. figure:: /images/user_guide/volume_grid.png
   :alt: Two maps at 4 m depth. With the lines alone, the clay between two lines is a small round spot with wide edges. With readings between the lines, it fills its true rectangle.
   :align: center
   :width: 100%

   Simulated clay of 20 ohm.m between two lines that are 10 m apart, in a ground of 300 ohm.m, 4 m deep. The black line is its true limit. Left: 204 measurements along the four lines. Right: 544
   measurements, along the lines and between them, in both directions.

Plan a grid
-----------

:func:`~watex.make_site_survey` prepares the measurements, and :class:`~watex.Ground3D` calculates what they would give over a ground that you choose. This shows before the field if your target can be seen:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_site_survey(rows=4, columns=12, spacing=5, row_spacing=10)
   >>> plan
   SiteSurvey(544 measurements, 48 electrodes, 55 x 30 m)
   >>> clay = wx.KnownVolume(20, easting=(15, 35), northing=(11, 19), depth=(2, 7))
   >>> ground = wx.Ground3D(300, zones=[clay])
   >>> site = ground.simulate(plan, random_state=0)
   >>> model = wx.ERT3D().fit(site)
   >>> under = model.block_.at(25, 15)
   >>> bool(under["resistivity"].min() < 40)
   True

``offsets`` says how many rows the voltage is from the current, and ``both`` adds the measurements along the columns. Any array works, with one or two electrodes far away too.

Read your measurements
----------------------

:func:`~watex.read_ert3d` reads a table, a file of RES3DINV, or a file of pyGIMLi and BERT. A table has one row for each measurement, with the place of each electrode in metres. An electrode without a
place is far away:

.. code-block:: pycon

   >>> import pandas as pd
   >>> table = pd.DataFrame(
   ...     {
   ...         "a_easting": [0, 5],
   ...         "a_northing": [0, 0],
   ...         "m_easting": [0, 5],
   ...         "m_northing": [5, 5],
   ...         "resistance": [3.2, 3.0],
   ...     }
   ... )
   >>> wx.read_ert3d(table)
   SiteSurvey(2 measurements, 4 electrodes, 5 x 5 m)

Give the hills with ``topography=``, a table of ``easting``, ``northing`` and ``elevation``, or with columns ``a_elevation`` to ``n_elevation``. They do not need to be at the electrodes.

Lines that you measured one by one, straight or not, become a site with :meth:`SiteSurvey.from_lines <watex.SiteSurvey.from_lines>`. Parts of a large grid come together with :func:`~watex.join_sites`.

Files of RES3DINV
-----------------

.. code-block:: python

   site = wx.read_ert3d("site.dat")
   print(site.log)
   model = wx.ERT3D().fit(site)
   wx.write_ert3d(site, "again.dat")

WATex reads what the file says after the measurements too, and uses it: the topography, the known regions, the limits between layers, the water, the walls of a tank, the metal casings and the
coordinates. ``site.log`` lists what was used and what was not.

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - In RES3DINV
     - In WATex
   * - Arrays 1 to 8, 10, 11 and 15, and electrodes in boreholes
     - :func:`~watex.read_ert3d`
   * - Vector array, with two voltages at right angles
     - Read as two measurements
   * - IP: chargeability, phase, percent frequency effect, metal factor
     - Read too. Use :class:`~watex.IP3D`
   * - Several dates in one file
     - :func:`~watex.read_ert3d_dates`, see :ref:`guide-volume-dates`
   * - Fixed regions, limits, water, tank
     - ``site.known``, see :ref:`guide-volume-settings` and :ref:`guide-volume-boreholes`
   * - Settings of the inversion
     - :class:`~watex.VolumeSettings`, see :ref:`guide-volume-settings`

Look before the inversion
-------------------------

``site.plot()`` draws the measurements on a map, ``site.plot(depth=(0, 5))`` only the shallow ones. After the inversion, ``model.electrodes_`` gives for each electrode the part of its measurements that is
doubtful. One with much more than the others had a bad contact or a wrong place.

When electrodes are not on one line, some arrangements have nearly no voltage. A small error of a place then changes the result much, even its sign. WATex counts an error of 1 % of the spacing for the places:
change it with ``place_error`` of :class:`~watex.VolumeSettings`.

What it does not do
-------------------

- The figure is a simulated ground. Real sites are on the next pages: :ref:`guide-volume-large`, :ref:`guide-volume-dates` and :ref:`guide-volume-boreholes`.
- The files were tested against the formats of the RES3DINV manual (version 3.19), and on two public files that were used with this program: see :ref:`guide-volume-res3dinv`. If one of yours is not read as you expect, please
  `tell us <https://github.com/earthai-tech/watex/issues>`__.
- Electrodes that move between two dates are not followed.

.. paper:: Loke and Barker (1996)
   :doi: 10.1111/j.1365-2478.1996.tb00162.x

   Loke, M. H., and Barker, R. D. (1996). Practical techniques for 3D resistivity surveys and data inversion. *Geophysical Prospecting*, **44**, 499–523.

.. code-dropdown:: /../scripts/generate_user_guide_volume_sites.py
   :language: python
   :title: View the script of the simulated figures
