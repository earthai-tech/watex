.. _tutorial-chaling-lines:

All the lines
=============

A leak is a body. It must appear on the neighbor lines, and on the lines that cross them. This page inverts the twenty
lines with the same settings, draws them with the same colors, and checks them where they cross.

Twenty inversions
-----------------

One line takes about half a minute. ``joblib`` comes with scikit-learn, and uses all the processors:

.. code-block:: python

   import pandas as pd
   import watex as wx
   from joblib import Parallel, delayed

   positions = pd.read_csv("positions.csv", index_col="line")


   def invert(name, file):
       """Invert one line, and keep its section and its quality."""
       ert = wx.ERT().fit(file)
       quality = {
           "misfit": ert.misfit_,
           "mean difference": ert.abs_error_,
           "doubtful": ert.n_doubtful_,
       }
       return ert.section_.assign(line=name), quality


   results = Parallel(n_jobs=-1)(
       delayed(invert)(name, file) for name, file in positions["file"].items()
   )
   sections = pd.concat([r[0] for r in results])
   sections.to_csv("sections.csv", index=False)
   quality = pd.DataFrame([r[1] for r in results], index=positions.index)

The next pages read ``sections.csv``, so they do not wait.

Quality of the lines
--------------------

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Line
     - Misfit (%)
     - Mean difference (%)
     - Doubtful measurements
   * - G1000
     - 9.8
     - 21
     - 82
   * - G1010
     - 12.1
     - 29
     - 86
   * - G1020
     - 15.1
     - 34
     - 77
   * - G1030
     - 16.0
     - 44
     - 84
   * - G1040
     - 7.4
     - 10
     - 49
   * - G1050
     - 9.0
     - 9
     - 12
   * - G1060
     - 9.8
     - 12
     - 40
   * - G1070
     - 6.5
     - 7
     - 41
   * - G2000
     - 4.1
     - 14
     - 87
   * - G2010
     - 8.8
     - 20
     - 58
   * - G2020
     - 9.7
     - 18
     - 45
   * - G2030
     - 10.0
     - 24
     - 53
   * - G2040
     - 7.5
     - 19
     - 56
   * - G2050
     - 9.9
     - 28
     - 70
   * - G2060
     - 12.5
     - 34
     - 62
   * - G3000
     - 4.3
     - 4
     - 12
   * - G3010
     - 5.1
     - 5
     - 6
   * - G3020
     - 7.7
     - 7
     - 8
   * - G3030
     - 3.6
     - 3
     - 14
   * - G3040
     - 9.3
     - 30
     - 72

On four clean lines (G1070, G3000, G3010 and G3030), WATex warns that the section still changed after 10 iterations. With ``max_iter=20``, all four stop by themselves after 10 to
12. G3000 changes the most: its misfit goes from 4.3 to 3.5 percent, and its resistivity by a usual factor of 1.16 between 5 and 27 m.

*Misfit* counts the doubtful measurements less, and *mean difference* counts them all. When the second is much larger than the first, the line has bad measurements
that the inversion put aside. This is the case of G1000 to G1030, as the check of the files said, and also of G2050, G2060 and G3040.

3000 lines
----------

.. figure:: /images/tutorials/chaling/lines_3000.png
   :alt: Sections of the five lines of the 3000 family.
   :align: center
   :width: 100%

   The black line is 100 ohm.m, the base of the waste. The red marks are the places where the report sees leakage zone 1.

The five sections are alike, and this is a good sign: each was calculated alone. The waste is 15 to 30 m thick. On G3000, its base goes down to 35 m
between 90 and 125 m.

2000 lines
----------

.. figure:: /images/tutorials/chaling/lines_2000.png
   :alt: Sections of the seven lines of the 2000 family.
   :align: center
   :width: 100%

   The red marks are the places where the report sees leakage zone 2.

The rock is open near 175 m on G2000, G2010 and G2020: the conductive zone goes down to the bottom of the section. On the next lines the
same body is still there, near 190 to 200 m, but it closes downwards on G2030 and G2040.

1000 lines
----------

.. figure:: /images/tutorials/chaling/lines_1000.png
   :alt: Sections of the eight lines of the 1000 family.
   :align: center
   :width: 100%

   The lines leave the landfill after 230 to 260 m and climb the hill.

G1000 to G1030 change a lot from one line to the next, although they are only 5 to 12 m apart. This is noise, not geology. G1040 to G1060 are more alike.

Crossings
---------

Two lines that cross see the same ground. Find the crossings, and compare the sections there:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> positions = pd.read_csv("positions.csv", index_col="line")
   >>> sections = pd.read_csv("sections.csv")
   >>> ends = {
   ...     name: row[1:].to_numpy(float).reshape(2, 2)
   ...     for name, row in positions.iterrows()
   ... }
   >>> def crossing(one, two):
   ...     """Distance of the crossing along both lines (m)."""
   ...     (a, b), (c, d) = ends[one], ends[two]
   ...     along = np.column_stack([(b - a) / 300, (c - d) / 300])
   ...     return np.linalg.solve(along, c - a)
   >>> crossing("G2010", "G3010").round(0)
   array([99., 87.])
   >>> def value(line, x, top, bottom):
   ...     """Mean resistivity of a line around one distance."""
   ...     here = sections[
   ...         (sections["line"] == line)
   ...         & sections["x"].between(x - 8, x + 8)
   ...         & sections["depth"].between(top, bottom)
   ...     ]
   ...     return np.exp(np.log(here["resistivity"]).mean())
   >>> rows = []
   >>> for one in positions.index:
   ...     for two in positions.index:
   ...         if one[1] >= two[1]:
   ...             continue
   ...         x = crossing(one, two)
   ...         if (x < 5).any() or (x > 290).any():
   ...             continue
   ...         for top, bottom in ((0, 8), (8, 16), (16, 27)):
   ...             v = value(one, x[0], top, bottom)
   ...             w = value(two, x[1], top, bottom)
   ...             rows.append((one[1] + two[1], top, v, w))
   >>> crossings = pd.DataFrame(
   ...     rows, columns=["pair", "top", "first_line", "second_line"]
   ... )
   >>> ratio = np.log(crossings["first_line"] / crossings["second_line"])
   >>> usual = ratio.abs().groupby([crossings["pair"], crossings["top"]])
   >>> np.exp(usual.median()).unstack("pair").round(1)
   pair   12   13   23
   top
   0     1.9  1.7  1.3
   8     3.2  2.9  1.3
   16    3.8  5.9  1.9

.. figure:: /images/tutorials/chaling/crossings.png
   :alt: Resistivity of one family against another, where the lines cross.
   :align: center
   :width: 90%

   Each point is one crossing. On the gray line, both sections agree.

The 2000 and 3000 lines agree within a factor of 1.3 to 1.9, also at the base of the waste. The 1000 lines do not agree with the others: a factor of almost 6 with
the 3000 lines at 16 to 27 m. The noise of G1000 to G1030 explains a part of it. G1040 to G1070 are cleaner and still disagree. Their relief, the
road, or a line that was not exactly where the map shows it are possible reasons, but the files can't tell.

**For the rest of the study, we use the 2000 and 3000 lines only.** The report also saw no leak on the 1000 lines, but these lines can't prove that there is none.

Next: :doc:`leaks`.
