.. _tutorial-ore-model:

Resistivity and chargeability in 3D
===================================

Invert the lines together
-------------------------

:class:`~watex.IP3D` inverts the resistivity of all the lines in 3D, then their chargeability in the same ground. Clean the lines as in :doc:`one_line`, then invert them. This takes about half a minute:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> def clean(survey):
   ...     work = wx.DataProcessor().fit(survey)
   ...     work.apply("bad_electrodes")
   ...     work.apply("ip_spikes")
   ...     return work.data_
   >>> places = pd.read_csv("electrodes.csv")
   >>> lines = {
   ...     name: (clean(wx.read_ert(f"{name}.csv", topography=path)), path)
   ...     for name, path in places.groupby("line")
   ... }
   >>> model = wx.IP3D().fit(lines)
   >>> model.n_data_
   3306
   >>> bool(model.misfit_ < 4), bool(model.ip_misfit_ < 1)
   (True, True)
   >>> block = model.block_
   >>> sorted(block.values)
   ['chargeability', 'resistivity']

``misfit_`` is in percent, and ``ip_misfit_`` in mV/V. Look at ``model.lines_`` too: a line with a larger misfit than the others needs a check of its place and its contacts.

Draw the block
--------------

.. code-block:: pycon

   >>> ax = block.plot(name="chargeability")

.. figure:: /images/tutorials/ore/block.png
   :alt: Block of the chargeability with an open corner, under the hill.
   :align: center
   :width: 90%

   The chargeability. ``block.plot()`` draws the resistivity.

The ore has 70 mV/V, but most of the red body shows 30 to 60. This is usual: an inversion spreads a body over a larger volume, with weaker values. The place is better known than the value.

Tonnage and false body
----------------------

The ore is polarized but not very conductive, so the rule has two parts: a chargeability over 25 mV/V, about three times that of the cover, and a resistivity over 150 ohm.m, which leaves out the graphite:

.. code-block:: pycon

   >>> rule = wx.TargetBodies(
   ...     resistivity=(150, None),
   ...     chargeability=(25, None),
   ...     density=2.8,
   ... )
   >>> ore = rule.fit(block)
   >>> ore.n_bodies_
   2

There are two bodies, but the site has only one ore. ``measured`` says which part of a body the measurements reach:

.. code-block:: pycon

   >>> ore.bodies_["measured"].round(1).to_dict()
   {1: 1.0, 2: 0.0}
   >>> print(ore.fit_log_[1])
   Body 2: the measurements reach only 0% of it. The rest is a guess, and the body can be false. Measure there before you drill.

Body 2 is false. It is beside the graphite, at the end of the lines and under them, where nothing was measured. The inversion had to place the polarization of the graphite somewhere, and
the rule kept the part that is not conductive. **Do not drill a body like this one.** Make the lines longer first.

Body 1 has about 470,000 m³, or 1.3 million tonnes of rock. The true ore has 710,000 m³ in the first 100 m, and 1,200,000 m³ in all. The volume depends on the limit that you choose:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Limit (mV/V)
     - Volume (m³)
     - Part of it that is really ore
   * - 20
     - 850,000
     - 51%
   * - 25
     - 470,000
     - 67%
   * - 30
     - 300,000
     - 76%
   * - 40
     - 130,000
     - 92%

.. _tutorial-ore-boreholes:

Borehole to drill first
-----------------------

A vertical borehole can miss a steep body, or follow only its side. :meth:`~watex.TargetBodies.plan_holes` finds the side to which the body goes down, and proposes a borehole that crosses it from that side:

.. code-block:: pycon

   >>> holes = ore.plan_holes(dip=60)
   >>> hole = holes.loc[1]
   >>> bool(abs(hole["azimuth"] - 270) < 5), float(hole["dip"])
   (True, 60.0)
   >>> ax = ore.plot(holes=holes.loc[[1]])

.. figure:: /images/tutorials/ore/holes.png
   :alt: The ore as an orange body with an inclined borehole, and the false body in blue at the side.
   :align: center
   :width: 90%

   Body 1 with its borehole, and the false body at the side of the block.

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Along the borehole
     - Expected
     - True
   * - Enters the ore
     - 32 m
     - 35 m
   * - Leaves the ore
     - 83 m
     - 82 m

The borehole begins at the east of the body and goes to the west, against the dip. ``holes`` also has the place and the elevation of its top, its length, and the chance to meet the body.

What the IP does not say
------------------------

- The tonnage is that of the polarized rock. The grade comes only from the cores.
- Graphite and pyrite without value are polarized too.
- These lines see little under 100 m. Use a longer spacing for a deeper ore.
- After the first boreholes, give the depths where they met the ore to ``fit`` with ``boreholes=``. The limit then follows them.

:ref:`guide-ip-ore` shows what to do for a massive and very conductive ore, which is harder to read.
