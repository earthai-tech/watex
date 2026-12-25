.. _guide-small-groups:

Water quality: Compare small groups of samples
==============================================

A survey of twenty samples is usual, because each analysis is expensive. Two rivers, two aquifers or two seasons are then compared with very few
values. :class:`~watex.GroupComparison` gives the size of each difference, says whether the samples show it, and what they could not have seen.

A group can be anything that a column of your table names: a river, an aquifer, a village, a season, a depth.

Two rivers near the sea
-----------------------

The file :download:`two_rivers.csv <data/two_rivers.csv>` holds an invented campaign: 16 stations on one river and 4 on another, with ions and metals
in mg/L. ``distance`` is in km along each river. ``<0.02`` is a value under the detection limit of the laboratory.

.. code-block:: pycon

   >>> import watex as wx
   >>> study = wx.GroupComparison(group="river").fit("two_rivers.csv")
   >>> names = ["quantity", "median_first", "median_second", "p_corrected", "result"]
   >>> study.table_[names].round(3)
      quantity  median_first  median_second  p_corrected               result
   0        pH         6.725          6.895        0.738  no clear difference
   1    oxygen         6.270          5.880        0.620  no clear difference
   2        Cl       150.700        671.050        0.013         South higher
   3        Na        89.450        373.400        0.013         South higher
   4       SO4        25.850         97.400        0.013         South higher
   5        Mg        13.450         48.300        0.013         South higher
   6        Fe         0.495          1.150        0.045         South higher
   7        Mn         0.049          0.140        0.013         South higher
   8        Zn         0.032          0.038        0.761  no clear difference
   9        Pb           NaN          0.008        0.620  no clear difference
   10       Cd           NaN            NaN          NaN  all under the limit

The first group is the first one of the file, here the North river. A median is empty when half of the values are under the detection limit.

.. figure:: /images/user_guide/groups_differences.png
   :alt: Difference between the two rivers for ten quantities, with intervals.
   :align: center
   :width: 85%

   ``study.plot()``. Each difference is divided by the usual spread of the samples, so all the quantities share one axis.

"No clear difference" does not mean that the rivers are equal. The interval says what is still possible.

Values under the detection limit
--------------------------------

.. code-block:: pycon

   >>> table = study.table_.set_index("quantity")
   >>> table.loc[["Fe", "Pb"], ["hidden", "difference", "low", "high"]].round(3)
             hidden  difference    low   high
   quantity
   Fe           0.0      -0.580 -0.940 -0.220
   Pb          55.0      -0.003 -0.016  0.005

For lead, 55 percent of the values are hidden. The test takes them as equal, and the interval lets each one be anywhere between zero and its limit.
Taking half of the limit as if it were measured makes a result look more certain than it is.

Cadmium is hidden everywhere: this laboratory cannot see it under 0.02 mg/L, and the limit for drinking water is 0.003 mg/L. The survey says nothing about
it. Check the detection limits before you pay for the analyses.

.. figure:: /images/user_guide/groups_samples.png
   :alt: Lead of each sample in the two rivers, with open triangles for the hidden values.
   :align: center
   :width: 75%

   ``study.plot("samples", quantity="Pb")``. With few samples, look at all of them.

Many quantities, many chances to be wrong
-----------------------------------------

With 24 independent quantities and no real difference, one test at 5 percent finds at least one false difference 71 times out of 100. So
``p_corrected`` takes the number of tests into account, and ``result`` follows it. ``low`` and ``high`` are for one quantity alone.

- ``correction="holm"``, the default, keeps the risk of a single false difference under 5 percent.
- ``correction="fdr"`` accepts that 5 percent of the differences found are false. It suits a first search.

The best way is to choose a few quantities before you see the values:

.. code-block:: pycon

   >>> few = wx.GroupComparison(group="river", scale="log").fit(
   ...     "two_rivers.csv", quantities=["Cl", "Fe", "Pb"]
   ... )
   >>> few.table_[["quantity", "difference", "low", "high", "result"]].round(3)
     quantity  difference    low   high               result
   0       Cl       0.227  0.121  0.406         South higher
   1       Fe       0.468  0.217  0.825         South higher
   2       Pb       0.431  0.000    inf  no clear difference

With ``scale="log"``, the difference is a ratio: the chloride of the North river is 0.23 times that of the South one. The ratio of lead has no upper end,
because hidden values can be almost zero.

Stations close to each other
----------------------------

Two stations that are 500 m apart on a river carry almost the same water, so they do not count for two. If the file has places, WATex measures how close
stations look alike, and widens the results:

.. code-block:: pycon

   >>> study.neighbours_.round(2)
      first second  likeness  samples  worth
   0  North  South       0.3       20  16.56

Here the 20 samples are worth about 17. The places are ``easting`` and ``northing``, ``longitude`` and ``latitude``, or ``distance`` along each
river. On simulated rivers where the likeness fades over three stations, the usual test found a false difference in 37 to 43 percent of the
cases instead of 5. With the correction, it is 2 to 8 percent, and up to 12 percent if it fades over six stations.

Samples for the next campaign
-----------------------------

.. code-block:: pycon

   >>> study.next_campaign([1, 1.5, 2]).round(2)
      size  samples  chance_now
   0   1.0       33        0.10
   1   1.5       15        0.30
   2   2.0       10        0.58

``size`` is the difference in standard deviations. This survey had 30 chances out of 100 to find a difference of 1.5, with its ten tests. The next one
needs 15 samples in each river to find it 80 times out of 100.

.. figure:: /images/user_guide/groups_campaign.png
   :alt: Chance to find three sizes of difference with 2 to 30 samples in each group.
   :align: center
   :width: 85%

   ``study.plot("campaign")``. The diamonds are the present survey.

Two groups of the same size are the best use of the money: 10 and 10 samples find a difference of 1.5 in 86 percent of the cases for one test, and 16
and 4 samples in 68 percent.

The same stations in two seasons
--------------------------------

When you go back to the same stations, name their column with ``paired_by``. Each station is compared with itself, so that the differences
between stations do not hide the season. The file :download:`two_seasons.csv <data/two_seasons.csv>` has nine invented stations:

.. code-block:: pycon

   >>> seasons = wx.GroupComparison(
   ...     group="season", paired_by="station", scale="log"
   ... ).fit("two_seasons.csv")
   >>> names = ["quantity", "difference", "low", "high", "result"]
   >>> seasons.table_[names].round(2)
     quantity  difference   low  high               result
   0       Cl        0.42  0.33  0.55           dry higher
   1       Fe        1.22  0.97  1.59  no clear difference

The chloride of the flood is 0.42 times that of the dry season. Without ``paired_by``, its interval goes from 0.28 to 0.76, and is more than twice as
wide.

What one campaign can show
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - It can show
     - It cannot show
   * - The state of these stations on these days
     - A season, a trend, or a "permanent" state
   * - A large difference between the groups
     - That two groups are equal
   * - Which quantities to follow
     - The cause of a difference

With 4 samples and none above a limit, up to half of the water could still be above it. For the limits of drinking water, see
:ref:`guide-water`.

Method of the calculation
-------------------------

The test compares the ranks of the values. Up to 60 samples, it counts all the ways to share them between the groups, so it needs no
normal law. With ``paired_by``, it is the test of Wilcoxon (1945) on the changes of the stations.

.. paper:: Mann and Whitney (1947)
   :doi: 10.1214/aoms/1177730491

   Mann, H. B., Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals
   of Mathematical Statistics*, **18**, 50-60.

The difference is the middle of all the differences between a sample of one group and one of the other (Hodges and Lehmann, 1963). On
simulated surveys, the 95 percent interval held the true difference in 95 percent of the cases, and in 99 percent with many hidden values. If the
stations look alike over long distances, this falls to 83 to 91 percent.

.. code-dropdown:: /../scripts/generate_user_guide_groups.py
   :language: python
   :title: View the script of the figures on this page
