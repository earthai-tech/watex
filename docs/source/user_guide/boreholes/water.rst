.. _guide-borehole-water:

Water boreholes
===============

A water borehole is a hole and a construction: tubes, screens that let the water in, gravel around them, and cement at the top. A good place can still give a poor borehole
when the screens are not in front of the water. The files are those of :ref:`guide-borehole-tables`.

Tables of the construction
--------------------------

Three tables are added to the rocks. Your own words are accepted for the parts, and a part whose name contains "screen", "slotted", "crépine" or "open hole" lets the water in.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Table
     - Columns
     - Example
   * - Construction
     - ``from``, ``to``, ``part``, ``diameter`` (mm)
     - screen, 15 to 24 m, 125 mm
   * - Fill, around the tubes
     - ``from``, ``to``, ``fill``
     - gravel, 14 to 62 m
   * - Inflows, seen by the driller
     - ``depth``, ``flow``
     - 18.5 m, 0.9 m3/h

.. code-block:: pycon

   >>> import watex as wx
   >>> names = "rocks", "construction", "fill", "inflows"
   >>> holes = wx.Boreholes(
   ...     {name: f"water_{name}.csv" for name in names},
   ...     "water_collars.csv",
   ... )
   >>> holes
   Boreholes(4 boreholes, 265 m, tables: rocks, construction, fill, inflows)

.. _guide-borehole-screens:

Screens and inflows
-------------------

:meth:`~watex.Boreholes.check_screens` compares the screens with the depths where the driller met water:

.. code-block:: pycon

   >>> found = holes.check_screens()
   >>> found[["hole", "screen", "inflows", "open"]]
     hole  screen  inflows  open
   0   F1     9.0        1     1
   1   F2    12.0        2     2
   2   F3    18.0        3     2
   3   F4     9.0        1     1
   >>> found["missed"][2]
   '38.5'
   >>> found["share"].round(2).tolist()
   [1.0, 1.0, 0.24, 1.0]

``missed`` gives the depths without a screen. F3 has 18 m of screen, the most of the four, but its main inflow at 38.5 m is behind a closed tube. Its screens face only 24% of the flow.
The other water can still come through the gravel, but with a larger :term:`drawdown`. ``above_water`` gives the metres of screen over the static level, where air enters and the screen gets old faster.

.. _guide-borehole-sheet:

Technical sheet
---------------

:meth:`~watex.Boreholes.plot_well` draws the rocks, the construction and the inflows on one page, to join to a report:

.. code-block:: pycon

   >>> figure = holes.plot_well("F3", info={"Village": "Invented"})
   >>> figure.savefig("F3.pdf")

.. figure:: /images/user_guide/borehole_sheet.png
   :alt: Technical sheet of the borehole F3 with its rocks, tubes, screens, gravel, inflows and static level

   Sheet of F3. The thickest arrow is the main inflow, in the fractured granite, and no screen is in front of it.

``info`` adds your own lines, such as the village, the date or the driller. ``test`` takes a fitted :class:`~watex.PumpingTest` and adds its results.
``flow_unit``, ``colors``, ``patterns``, ``title`` and ``height`` change the rest.

After the drilling
------------------

- The flow that the borehole can give for years: :ref:`guide-pumping`.
- The depth of the inflows before the drilling: :class:`~watex.InflowDepth`.
- The rocks along a line, with a section: :ref:`guide-borehole-line`.

What the sheet does not say
---------------------------

- **The flow of each inflow is rough.** Drillers estimate it while they drill. Trust the depths more than the flows.
- **A screen in front of the water is not enough.** Gravel of the wrong size, or a borehole that was not cleaned, also reduce the flow. A pumping test in steps shows it.

.. code-dropdown:: /../scripts/generate_user_guide_boreholes_water.py
   :language: python
   :title: View the script that draws the figure of this page
