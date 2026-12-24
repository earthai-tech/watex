.. _tutorial-chaling-lines:

All the lines
=============

A leak is a body. It must appear on the neighbor lines, and on the lines that cross them. This page inverts the twenty
lines with the same settings, draws them with the same colors, and checks them where they cross.

Twenty inversions
-----------------

One line takes about one minute. ``joblib`` comes with scikit-learn, and uses all the processors:

.. code-block:: python

   import pandas as pd
   import watex as wx
   from joblib import Parallel, delayed

   positions = pd.read_csv("positions.csv", index_col="line")


   def invert(name, file):
       """Invert one line, and keep its section and its quality."""
       ert = wx.ERT(max_iter=20).fit(file)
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
     - 14.2
     - 21
     - 52
   * - G1010
     - 17.5
     - 28
     - 48
   * - G1020
     - 8.6
     - 27
     - 81
   * - G1030
     - 14.6
     - 40
     - 86
   * - G1040
     - 8.6
     - 10
     - 28
   * - G1050
     - 9.5
     - 9
     - 2
   * - G1060
     - 11.5
     - 12
     - 23
   * - G1070
     - 8.8
     - 8
     - 21
   * - G2000
     - 5.5
     - 13
     - 59
   * - G2010
     - 12.6
     - 20
     - 34
   * - G2020
     - 11.9
     - 18
     - 28
   * - G2030
     - 12.5
     - 23
     - 35
   * - G2040
     - 11.4
     - 19
     - 35
   * - G2050
     - 5.2
     - 22
     - 83
   * - G2060
     - 16.3
     - 33
     - 40
   * - G3000
     - 3.1
     - 2
     - 7
   * - G3010
     - 3.2
     - 3
     - 7
   * - G3020
     - 7.3
     - 6
     - 5
   * - G3030
     - 3.0
     - 2
     - 3
   * - G3040
     - 12.7
     - 29
     - 39

By default, WATex stops after 10 iterations. This was not enough for G3000 and G3010: with ``max_iter=20``, their misfit falls from more than 5 to
3 percent. Three noisy lines, G1020, G1030 and G2050, still change after 20 iterations, and WATex warns about them. More iterations would only follow the noise.

*Misfit* counts the doubtful measurements less, and *mean difference* counts them all. When the second is much larger than the first, the line has bad measurements
that the inversion put aside. This is the case of G1000 to G1030, as the check of the files said, and also of G2000, G2050, G2060 and G3040.

3000 lines
----------

.. figure:: /images/tutorials/chaling/lines_3000.png
   :alt: Sections of the five lines of the 3000 family.
   :align: center
   :width: 100%

   The black line is 100 ohm.m, the base of the waste. The red marks are the places where the report sees leakage zone 1.

The five sections are alike, and this is a good sign: each was calculated alone. The waste is 15 to 30 m thick. On G3000, its base goes down to 38 m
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
   0     2.0  1.9  1.4
   8     3.3  2.9  1.5
   16    3.9  3.7  1.6

.. figure:: /images/tutorials/chaling/crossings.png
   :alt: Resistivity of one family against another, where the lines cross.
   :align: center
   :width: 90%

   Each point is one crossing. On the gray line, both sections agree.

The 2000 and 3000 lines agree within a factor of 1.4 to 1.6, also at the base of the waste. The 1000 lines do not agree with the others: a factor of almost 4 with
the others at 16 to 27 m. The noise of G1000 to G1030 explains a part of it. G1040 to G1070 are cleaner and still disagree. Their relief, the
road, or a line that was not exactly where the map shows it are possible reasons, but the files can't tell.

**For the rest of the study, we use the 2000 and 3000 lines only.** The report also saw no leak on the 1000 lines, but these lines can't prove that there is none.

Next: :doc:`leaks`.
