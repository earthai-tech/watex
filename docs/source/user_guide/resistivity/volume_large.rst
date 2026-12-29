.. _guide-volume-large:

3D ERT: Large sites over hills
==============================

An old heap of slag is measured with 14 lines that go up and down its sides. Inverted one by one, each line would forget that the current also turns around the heap. :class:`~watex.ERT3D` takes them
all together, with the true shape of the ground.

.. figure:: /images/user_guide/volume_slag_heap.png
   :alt: Map of the electrodes on a long heap 14 m high, and three maps of the resistivity. The top layer is resistive, the ground below conducts well.
   :align: center
   :width: 100%

   577 electrodes on a heap 14 m high, and what is 1, 3.5 and 7 m under its surface.

.. code-block:: python

   site = wx.read_ert3d("slagdump3d.ohm")
   model = wx.ERT3D().fit(site)
   model.block_.plot_depths([1, 3.5, 7])

The data are ``slagdump3d.ohm`` of the `example data of pyGIMLi <https://github.com/gimli-org/example-data>`__ (CC BY 4.0): 4245 measurements. The first metre of the heap has 20 to 70 ohm.m in most places. Deeper it conducts
much better, often less than 10 ohm.m.

Is it right?
------------

Nobody published what is inside, so we tested what can be tested:

- The volume explains the measurements within 4 %.
- One measurement of ten was hidden. The volume of the others predicts them with a usual error of 3.1 %. One of ten of them is missed by more than 17 %.
- With ``error=0.1`` in place of the default 0.03, the hidden ones are missed by 6.8 %. So the default is better here.

The lines are 10 m apart. A spot between two of them, seen at one depth only, is a guess. Read the large parts of the maps, not each spot.

Time and memory
---------------

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Site, on a computer with 4 cores
     - Time
     - Memory
   * - 279 electrodes on a slope, 2849 measurements
     - 15 seconds
     - 1.1 GB
   * - 577 electrodes over hills, 4245 measurements
     - 4 to 5 minutes
     - 8 GB
   * - 1200 electrodes over hills, 10,740 measurements, simulated, with the settings below
     - 80 seconds
     - 3.3 GB

For a larger site:

.. code-block:: pycon

   >>> import watex as wx
   >>> settings = wx.VolumeSettings(part_size=400, block_width=2)
   >>> model = wx.ERT3D(settings=settings)

- ``part_size``: a site with more electrodes than this is calculated in parts that overlap, which needs less memory. The inversion stays one, without a seam. On a test site, the parts gave the same values as the whole
  within 0.5 % for 95 % of the measurements.
- ``block_width=2`` makes the blocks twice as wide, and needs about four times less memory for them. Not for a ground that changes much from one electrode to the next: on the heap, it left twice as much of the data unexplained.
- ``merge_electrodes``: a cable that is pulled, or lines placed with a GPS, give thousands of electrodes nearly at the same places. This joins them, and corrects the resistances:

.. code-block:: pycon

   >>> plan = wx.make_site_survey(rows=3, columns=8, spacing=2)
   >>> site = wx.Ground3D(100).simulate(plan, random_state=0)
   >>> away = wx.join_sites([site, site], shifts=[(0, 0), (0.3, 0.2)])
   >>> away
   SiteSurvey(238 measurements, 48 electrodes, 14.3 x 4.2 m)
   >>> away.merge_electrodes(0.8)
   SiteSurvey(119 measurements, 24 electrodes, 14 x 4 m)

Parts measured on other days
----------------------------

With one instrument and a large site, you move the cables. :func:`~watex.join_sites` puts the parts together, and electrodes used twice are counted once. Leave one row in common between two parts, to
compare their values.

What it does not do
-------------------

- Sites of more than 577 electrodes were tested on calculated grounds only, up to 1200 electrodes.
- Steep slopes between two electrodes are drawn straight. Give more points of the ground with ``topography=`` where it breaks.

.. code-dropdown:: /../scripts/check_real_sites.py
   :language: python
   :title: View the script of this page
