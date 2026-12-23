.. _tutorial-chaling-files:

Survey files
============

A survey of twenty lines has good lines and bad lines. Find out which is which before any inversion, because
an inversion always gives a section, even from noise. This page reads the files, looks for impossible values, and compares
the lines that the team measured twice.

Lines on the ground
-------------------

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> positions = pd.read_csv("positions.csv", index_col="line")
   >>> len(positions), list(positions.columns)
   (20, ['file', 'start_easting', 'start_northing', 'end_easting', 'end_northing'])

``positions.csv`` was read on the map of the survey report. The first electrode of each line is its start, and the
electrodes are 5 m apart.

.. figure:: /images/tutorials/chaling/map.png
   :alt: Map of the twenty lines and of the two zones of the report.
   :align: center
   :width: 85%

   The three families of lines. The dots are the first electrodes. The red ellipses are the two leakage zones that the
   survey team drew in its report. The dashed line is the landfill, copied from its map.

Chinese coordinates
-------------------

The map of the report is marked CGCS2000, the national system of China since 2008. But drawn with it, the lines fall on the forest: the landfill comes out about
108 m too far west and 2 m too far south. China used two other systems before, and the usual shift from each of them to CGCS2000 is `published
<https://www.jishulink.com/post/1810475>`__. Compare them with ours:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - System of the numbers
     - North (m)
     - East (m)
     - Fits
   * - Beijing 1954
     - -62 to -29
     - -56 to 84
     - no
   * - Xi'an 1980
     - -9 to 43
     - 76 to 119
     - **yes**
   * - This landfill, on the image
     - 2
     - 108
     -

So the numbers are very probably in Xi'an 1980, although the map says CGCS2000. The exact parameters between the two are not public, so the shift was measured
here, on the outline of the landfill. It is good to about 10 m. With ``easting`` and ``northing`` from the report, a point for the GPS is then:

.. code-block:: python

   from watex.utils.geo import to_latlon

   latitude, longitude = to_latlon(easting + 108, northing + 2, epsg=4547)

4547 is CGCS2000 with the central meridian 114°E. :ref:`plot_map <guide-maps>` has the same correction as an option, ``shift``. The satellite maps of this tutorial are in
CGCS2000, without their coordinates.

.. warning::

   Phone maps made in China, such as Amap and Tencent Maps, use a third system, GCJ-02, which is moved on purpose by several hundred metres. Convert the point before
   you type it there.

The image is from January 2023, two years after the survey.

The lines of one family are parallel, about 4 to 12 m apart. The three families cross, so many places were seen from two directions.

One file
--------

Each file is in the format of Res2dinv. :func:`~watex.read_ert` finds the array and the electrodes:

.. code-block:: pycon

   >>> line = wx.read_ert("3010_RES2D.dat")
   >>> line
   ElectricalSurvey(570 measurements, 60 electrodes from 0 to 295 m)
   >>> line.to_frame().head(3)
         a     b     m     n  resistivity  resistance
   0   0.0  15.0   5.0  10.0      549.885   17.503383
   1   5.0  20.0  10.0  15.0      604.524   19.242597
   2  10.0  25.0  15.0  20.0      519.983   16.551573

It is a Wenner array: the four electrodes are at equal distances, from 5 to 95 m.

Impossible values
-----------------

An apparent resistivity can't be negative with this array on almost any ground. Count the negative values, and the jumps between neighbors:

.. code-block:: pycon

   >>> def check(file):
   ...     """Count negative values and jumps in one file."""
   ...     table = wx.read_ert(file).to_frame()
   ...     spacing = table["m"] - table["a"]
   ...     good = table["resistivity"].where(table["resistivity"] > 0)
   ...     log = np.log(good)
   ...     beside = log.groupby(spacing).transform(
   ...         lambda s: s.rolling(3, center=True).median()
   ...     )
   ...     jumps = (log - beside).abs() > np.log(1.3)
   ...     return {
   ...         "measurements": len(table),
   ...         "negative": int(good.isna().sum()),
   ...         "jumps (%)": round(100 * jumps.mean(), 1),
   ...     }
   >>> quality = pd.DataFrame(
   ...     {name: check(file) for name, file in positions["file"].items()}
   ... ).T
   >>> quality.astype({"measurements": int, "negative": int})
          measurements  negative  jumps (%)
   G1000           570        13        9.3
   G1010           570        21       12.8
   G1020           570        26       12.6
   G1030           570        24       14.0
   G1040           570         6        8.8
   G1050           570         2        5.3
   G1060           570         7        8.1
   G1070           570         0        5.1
   G2000           570         6        8.8
   G2010           570         4        9.1
   G2020           570         3       14.2
   G2030           570        10        8.6
   G2040           570         4        8.1
   G2050           570        11        9.1
   G2060           570        13        9.6
   G3000           570         0        3.9
   G3010           570         0        3.9
   G3020           570         0        4.6
   G3030           570         0        4.6
   G3040           570        10       11.4

A jump is a value that differs by more than 30 percent from the median of itself and its two neighbors.

- **Lines G3000 to G3030** are clean: no negative value, and few jumps.
- **Lines G1000 to G1030** are the worst, with 13 to 26 negative values each.
- **G3040** is not as good as the other lines of its family.

Where are the negative values of the worst lines?

.. code-block:: pycon

   >>> def negative_rows(name):
   ...     """Count the negative values at each electrode distance."""
   ...     table = wx.read_ert(positions.loc[name, "file"]).to_frame()
   ...     spacing = (table["m"] - table["a"]).astype(int)
   ...     return spacing[table["resistivity"] <= 0].value_counts()
   >>> worst = ["G1000", "G1010", "G1020", "G1030"]
   >>> {name: int(negative_rows(name).get(15, 0)) for name in worst}
   {'G1000': 9, 'G1010': 13, 'G1020': 20, 'G1030': 18}

60 of the 84 negative values are at one distance, 15 m. The ground can't choose one distance, so this comes from the instrument or the cable. WATex
leaves negative values out. The other values at 15 m look normal, and leaving them out too did not improve the sections.

.. figure:: /images/tutorials/chaling/noise.png
   :alt: Apparent resistivity along a clean line and along a noisy line.
   :align: center
   :width: 100%

   The same three electrode distances on two lines. On G3010 the curves are smooth. On G1020 the values jump. The red triangles at the bottom are negative values.

Lines measured twice
--------------------

Five lines have two files. The second series has a number that ends in 1. They tell the precision of the instrument:

.. code-block:: pycon

   >>> def repeat(first, second):
   ...     """Compare two series of the same line."""
   ...     a, b = (
   ...         wx.read_ert(f"{n}_RES2D.dat")
   ...         .to_frame()
   ...         .set_index(["a", "b", "m", "n"])["resistivity"]
   ...         for n in (first, second)
   ...     )
   ...     both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
   ...     both = both[(both > 0).all(axis=1)]
   ...     change = 100 * np.log(both["a"] / both["b"]).abs()
   ...     return {
   ...         "usual change (%)": round(change.median(), 2),
   ...         "over 10% (%)": round(100 * (change > 10).mean(), 1),
   ...     }
   >>> pairs = [(1010, 1011), (1050, 1051), (1070, 1071)]
   >>> pairs += [(2020, 2021), (3000, 3001)]
   >>> pd.DataFrame({f"G{a}": repeat(a, b) for a, b in pairs}).T
          usual change (%)  over 10% (%)
   G1010              0.98          22.5
   G1050              0.20           2.8
   G1070              0.18           3.9
   G2020              0.27           3.9
   G3000              0.24           1.9

.. figure:: /images/tutorials/chaling/repeats.png
   :alt: Second series against first series for G3000 and G1010.
   :align: center
   :width: 100%

   The two series of G3000 are equal. On G1010, one point out of five changed by more than 10 percent.

On four of the five lines, the two series differ by only 0.2 to 0.3 percent. G1010 is different: **its noise is real, and it changes with
time**. Do not trust a detail that only G1000 to G1030 show.

.. tip::

   A small repeat error does not mean that the section will fit as well. A bad contact, a pipe or a steep slope gives the same wrong value twice. The next page shows it.

Next: :doc:`one_line`.
