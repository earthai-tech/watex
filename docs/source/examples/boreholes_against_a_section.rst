.. _example-boreholes:

Boreholes against a section
===========================

Four boreholes and one line cross the same field. In three boreholes, the granite is where the section shows it. In the fourth one, it is not. Is the section wrong, or the table? This study compares them one by one, finds the error, and then
uses both to plan the next borehole.

The boreholes are invented and the line is simulated. Here are the tables, as somebody typed them from the sheets of the driller:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> collars = pd.DataFrame(
   ...     {
   ...         "hole": ["F1", "F2", "F3", "F4"],
   ...         "easting": [40, 95, 140, 200],
   ...         "northing": 0,
   ...         "elevation": 0,
   ...         "length": 60,
   ...     }
   ... )
   >>> rocks = pd.DataFrame(
   ...     {
   ...         "hole": ["F1", "F1", "F2", "F2", "F3", "F3", "F4", "F4"],
   ...         "from": [0, 9, 0, 14, 0, 12, 0, 10],
   ...         "to": [9, 60, 14, 60, 12, 60, 10, 60],
   ...         "rock": ["clay", "granite"] * 4,
   ...     }
   ... )
   >>> holes = wx.Boreholes({"rocks": rocks}, collars)
   >>> len(holes.check())
   0

``check`` finds no problem: the layers follow each other, and no depth is impossible. A wrong number that is possible needs another witness.

Section beside the boreholes
----------------------------

The line has 48 electrodes, one each 5 m. The clay has 90 ohm.m, the granite 1500, and the true top of the granite goes down to 21 m at 140 m:

.. code-block:: pycon

   >>> plan = wx.make_survey("schlumberger", n_electrodes=48, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(1500)
   >>> places = [0, 40, 95, 140, 200, 235]
   >>> depths = [8, 9, 14, 21, 10, 9]
   >>> for x in range(0, 235, 5):
   ...     top = float(np.interp(x + 2.5, places, depths))
   ...     rho[mesh.box(x=(x, x + 5), depth=(0, top))] = 90
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> ert = wx.ERT(style="sharp", error="auto").fit(line)

``find_top`` gives the granite in each borehole, and ``find_rock`` in the section:

.. code-block:: pycon

   >>> ends = [(0, 0), (235, 0)]
   >>> tops = holes.find_top("granite", line=ends, max_distance=5)
   >>> rock = ert.find_rock()
   >>> tops["section"] = np.interp(tops["x"], rock["x"], rock["depth"])
   >>> tops[["hole", "x", "rock_depth", "section"]].round(1)
     hole      x  rock_depth  section
   0   F1   40.0         9.0     10.5
   1   F2   95.0        14.0     14.7
   2   F3  140.0        12.0     19.2
   3   F4  200.0        10.0     11.5

.. figure:: /images/examples/boreholes_section.png
   :alt: Four boreholes over a section. In F3 the granite begins in the conductive clay of the section.
   :align: center
   :width: 100%

   The boreholes over the section. In F3, the granite would begin in the middle of the conductive ground.

The section is 0.7 to 1.5 m deeper than F1, F2 and F4, which is its usual error. At F3 it is 7 m deeper. This is another kind of difference.

Borehole left out
-----------------

Before you accuse a table, give the section its best chance. Refine it with the three other boreholes only, and ask it for the depth at F3:

.. code-block:: pycon

   >>> others = tops.loc[tops["hole"] != "F3", ["x", "rock_depth"]]
   >>> hidden = ert.refine(others, rock=1500, reach=30).find_rock()
   >>> at_f3 = np.interp(140, hidden["x"], hidden["depth"])
   >>> print(f"{at_f3:.0f} m at F3, without F3")
   23 m at F3, without F3

.. figure:: /images/examples/boreholes_check.png
   :alt: Depth of the granite in the section, alone and with three boreholes, beside the four boreholes.
   :align: center
   :width: 90%

   The three good boreholes lie near the curves. F3 is far from both of them.

The section corrected by its neighbours goes farther from 12 m, and not nearer. So the driller's sheet is opened again: it says **21**, and the two digits were turned around when it was typed.

Next borehole
-------------

With the right depth, the four boreholes and the line work together. The next borehole is planned at 170 m:

.. code-block:: pycon

   >>> rocks.loc[rocks["hole"] == "F3", ["from", "to"]] = [[0, 21], [21, 60]]
   >>> right = wx.Boreholes({"rocks": rocks}, collars)
   >>> tops = right.find_top("granite", line=ends, max_distance=5)
   >>> final = ert.refine(tops, rock=1500).find_rock()
   >>> print(round(float(np.interp(170, final["x"], final["depth"])), 1))
   15.3

.. figure:: /images/examples/boreholes_final.png
   :alt: Top of the granite from the line alone and with four boreholes, beside the simulated one.
   :align: center
   :width: 90%

   The granite after the correction. The steps are the rows of blocks of the section.

The simulated depth is 15.5 m. With the wrong 12 m in the table, the same line gives 11 m there, more than 4 m too shallow. The
misfit is 3.1 percent in both cases, so it does not warn you.

Decision
--------

1. Correct F3 in the table, and write in the file who corrected it and from which sheet.
2. Plan 17 m of casing through the clay at 170 m: 15 m, and 2 m for the error of the section.
3. Compare every borehole with the section before :meth:`~watex.ERT.refine`, never after: once a depth is given, the section agrees with it.

.. warning::

   A difference does not always mean a wrong table. A borehole can be some metres beside the line, meet a boulder, or stop on a hard layer that is not the granite. Do not change a depth because a section says so: look for the
   sheet, the cuttings or the driller.

:ref:`guide-borehole-tables` explains the tables and their checks, and :ref:`guide-ert-rock-depth` how boreholes guide a section.

.. code-dropdown:: /../scripts/generate_example_boreholes_against_a_section.py
   :language: python
   :title: View the script of the figures on this page
