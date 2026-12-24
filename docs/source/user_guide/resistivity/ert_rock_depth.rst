.. _guide-ert-rock-depth:

ERT: Refine a section with boreholes
====================================

The deepest measurements of a line see little of the rock. The section often shows it too weak, too deep and without a clear
limit. A borehole knows the depth of the rock, but only at one place. :meth:`~watex.ERT.refine` puts the two together.

.. figure:: /images/user_guide/ert_rock_depth.png
   :alt: Three sections of the same line. Without boreholes the rock is weak. With them it is strong, at the right depth or too deep.
   :align: center
   :width: 100%

   Simulated line over low hills, with granite of 4,000 ohm.m under the dashed line. Top: the measurements alone. Middle: with the depth of the
   granite in three boreholes. Bottom: the same, with depths that are 15 m too large. The black lines
   are the boreholes. ``reach=150`` joins them, and the steps are the rows of blocks.

All three sections explain the measurements equally well, within 3 percent. In the first one, the granite has only 160 to 470 ohm.m
just under its true top. This is not an error of the calculation: the measurements can not decide.

Give the depths
---------------

Fit the line first. Then give the distance of each borehole along the line, and the depth where it entered the rock:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "schlumberger", n_electrodes=30, dipoles=(1, 2), separations=range(1, 6)
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(3000)
   >>> rho[mesh.box(depth=(0, 14))] = 70
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> ert = wx.ERT().fit(line)
   >>> better = ert.refine({40: 14, 95: 14}, rock=2500)
   >>> list(better.guides_)
   ['x', 'rock_depth', 'resistivity', 'source', 'before', 'after']

``better`` is a new model, and ``ert`` does not change. ``guides_`` has the resistivity of the rock before and after. To see both
sections with the same colors:

.. code-block:: pycon

   >>> figure = wx.plot_lines({"Before": ert, "After": better})

With a topography
-----------------

Give the depths from the ground at the borehole, as the driller measures them. If the line has a topography, the refinement follows
it: nothing else is needed. If you only know the elevation of the rock, subtract it from the elevation of the ground.

The section shows the boreholes, from the ground to the rock. ``wx.option_context(section_boreholes=False)`` hides them.

What you can give
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Option
     - What it does
   * - ``boreholes``
     - Distances and depths, or a table with ``x`` and ``rock_depth``. The column ``weathered`` of :func:`~watex.read_boreholes`
       serves too. A borehole without a depth did not reach the rock, and is left out
   * - ``soundings``
     - Fitted soundings at their distances, such as ``{250: sounding}``. The last layer is the rock. A sounding with a long AB
       sees deeper than the line, but its depth is less sure than that of a borehole
   * - ``rock``
     - The usual resistivity of the rock. Without it, the section can give much too high values, because only the depth is known
   * - ``reach``
     - How far a depth is used on each side, 10 electrode spacings by default. Closer boreholes are joined by a straight line

For a layer other than the rock, a fault or a zone of any shape, write a :class:`~watex.KnownZone` or a border: see
:ref:`guide-ert-blocks`.

Before you trust the result
---------------------------

.. warning::

   A good RMS does not prove that the depth is right. In the bottom section above, the depths are wrong by 15 m, and the RMS is as
   good as in the two others.

- Use only depths that were seen: the cuttings, or a change in the speed of the drilling. A depth that was read on the first section adds
  nothing.
- Between two boreholes, the top of the rock is a straight line that you gave, not a result.
- Check the distance along the line. A borehole beside the line can have another depth.
- Keep one borehole out, refine with the others, and compare. This is the only real test.
- In the report, show the two sections, and name the boreholes that were used.

In SBC, a small window takes the same depths: see :ref:`app-rock`.

.. code-dropdown:: /../scripts/generate_user_guide_ert_rock_depth.py
   :language: python
   :title: View the script of the figure on this page
