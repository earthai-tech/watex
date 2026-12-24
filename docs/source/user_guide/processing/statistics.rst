.. _guide-statistics:

Statistics and data quality
===========================

Can you trust these measurements? The inversion can not tell: it makes a section from any numbers.
:class:`~watex.DataStatistics` answers with tables and figures, for soundings, profiles, lines of resistivity and IP, and
recordings at several frequencies. It never changes the data.

The example of this page is a simulated line, so the errors are known. The ground has a conductive layer of 5 m and a
conductive body between 60 and 85 m. Each reading has an error of 3 percent. Then the electrode at 105 m gets a poor
contact, and 12 readings are multiplied by 3. A part of the line is measured twice, with the current and the potential
electrodes exchanged.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=30)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(800)
   >>> rho[mesh.box(depth=(0, 5))] = 80
   >>> rho[mesh.box(x=(60, 85), depth=(5, 60))] = 40
   >>> field = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> field = field.to_frame()[[*"abmn", "resistance"]]
   >>> rng = np.random.default_rng(3)
   >>> turned = field.sample(100, random_state=1)
   >>> turned[[*"abmn"]] = turned[[*"mnab"]].to_numpy()
   >>> turned["resistance"] *= rng.lognormal(0, 0.03, 100)
   >>> field = pd.concat([field, turned], ignore_index=True)
   >>> bad = (field[[*"abmn"]] == 105).any(axis=1)
   >>> field.loc[bad, "resistance"] *= rng.lognormal(0, 0.4, bad.sum())
   >>> wrong = rng.choice(len(field), 12, replace=False)
   >>> field.loc[wrong, "resistance"] *= 3
   >>> work = wx.DataProcessor().fit(wx.read_ert(field))

Quality score
-------------

``score_`` goes from 0 to 100, and ``advice_`` says what to do, the most important first.

.. code-block:: pycon

   >>> stats = wx.DataStatistics().fit(work)
   >>> print(round(stats.score_))
   63
   >>> for text in stats.advice_:
   ...     print(text.split(". ")[0])
   Electrodes: 1 to check: 105 m
   Suspicious measurements: 4.3 %

.. figure:: /images/user_guide/statistics_score.png
   :alt: Bars from 0 to 100 for the total and seven checks. Electrodes has the lowest one.
   :align: center
   :width: 75%

   The total, then its reasons, the worst first.

The score is in the middle between the mean of the checks and the worst check, because one serious problem spoils an
inversion even if the rest is good. From 80 the data are good. Between 60 and 80, follow the advice. Under 60, correct the
data first. These limits are a choice of WATex and not a standard. ``stats.table("quality")`` gives the number behind each
bar.

For the electrodes, the number is the part of the measurements that use a bad one: at a quarter, this check is 0.

The checks depend on the data. A sounding has the jumps where MN changes, and the rises of more than 45 degrees, which no
layers can give. IP has the sign and the noise of the phase. A file of a Syscal has its deviation, contacts, voltage and
current.

Suspicious measurements
-----------------------

A wrong reading does not fit its neighbours. WATex passes a plane through the 12 nearest measurements of the pseudosection,
or a line through the 6 nearest points of a sounding or a profile, without the reading itself. A neighbour that disagrees with
the others counts less. A reading is suspicious if its distance from the plane is more than 5 times the usual one, for the
whole line and also around it. So a limit in the ground, where all the distances are large, is not taken for an error.

.. code-block:: pycon

   >>> table = stats.table("outliers")
   >>> len(table), int(table.index.isin(wrong).sum())
   (19, 11)
   >>> stats.table("outlier_methods")["found"]
   method
   neighbours    19
   median         0
   box            0
   Name: found, dtype: int64

WATex finds 11 of the 12 wrong readings. The twelfth, and the 8 others in the table, use the bad electrode of the next section:
there, all the readings are far from each other. The two usual methods, the distance from the median
and the box plot, find nothing here: a resistivity multiplied by 3 is still an ordinary value for this line. They can also take
a good conductive body for an error, so ``"neighbours"`` is the default.

Bad electrodes
--------------

One bad electrode spoils all its measurements. The table ``electrodes`` finds the worst one, leaves its measurements out, and
looks for the next one [#tso]_. The step ``bad_electrodes`` of the processing rejects the same ones.

.. code-block:: pycon

   >>> electrodes = stats.table("electrodes")
   >>> electrodes.loc[electrodes["check"], ["x", "ratio"]].round(1)
                  x  ratio
   electrode
   22         105.0    5.2

.. figure:: /images/user_guide/statistics_suspects_and_electrodes.png
   :alt: A pseudosection with 19 circled points, and bars for each electrode with one much higher at 105 m.
   :align: center
   :width: 95%

   Left: the suspicious measurements. Right: the usual difference between the measurements of each electrode and their
   neighbours.

The measurements of the electrode at 105 m are 34 percent from their neighbours, against about 5 percent for the others.

.. warning::

   A vertical limit between two rocks can look like a bad electrode. WATex looks for an electrode that stands alone, whose
   values jump from one to the next. On 162 simulated lines, a good electrode was still marked on 9 of them, and 139 of 162 bad ones
   were found. Look at the map of the quality, and at the ground, before you reject an electrode.

Repeats, reciprocals and error of the data
------------------------------------------

The best way to know the error is to measure again. Exchanging the current and the potential electrodes gives the same
resistance, and WATex finds these pairs alone. In a sounding, it also compares the two MN at the same AB/2.

.. code-block:: pycon

   >>> repeats = stats.table("repeats")
   >>> repeats[["pairs", "median_percent", "worst_tenth_percent"]].round(1)
               pairs  median_percent  worst_tenth_percent
   kind
   reciprocal    100             2.8                 67.9

Half of the pairs differ by less than 3 percent, but one in ten by more than 68 percent: a few readings are very wrong, and the
others are good. Reject the bad ones, with the steps of :ref:`guide-processing-steps`.

.. code-block:: pycon

   >>> x = electrodes.loc[electrodes["check"], "x"]
   >>> rows = work.table_[[*"abmn"]].isin([*x]).any(axis=1)
   >>> work = work.apply("reject", rows=np.flatnonzero(rows))
   >>> stats = wx.DataStatistics().fit(work)
   >>> work = work.apply("reject", rows=stats.table("outliers").index)
   >>> stats = wx.DataStatistics().fit(work)
   >>> print(round(stats.score_), stats.advice_)
   93 []

Now the pairs give the error of the good measurements. It is a floor plus a part of the resistance:

.. math::
   :label: eq-error-model

   \sigma_R = \sigma_0 + p \, |R|

where :math:`\sigma_R` is the error of the resistance (ohm), :math:`\sigma_0` the floor (ohm), :math:`p` the part, and
:math:`R` the resistance (ohm).

.. code-block:: pycon

   >>> stats.table("error_model")[["count", "floor_ohm", "percent"]].round(1)
               count  floor_ohm  percent
   source
   reciprocal     82        0.0      2.3
   neighbours    367        0.0      5.1

.. figure:: /images/user_guide/statistics_reciprocals.png
   :alt: Reciprocal resistances against each other on a line, and their error against the resistance.
   :align: center
   :width: 95%

   Left: all the pairs, before the correction. The points far from the line are bad readings. Right: the error after it. It is
   a constant part of the resistance here, without a floor.

The reciprocals were made with an error of 3 percent on one of the two readings, which is 2.1 percent for each one on average,
and WATex finds 2.3 percent. The neighbours give more, 5.1 percent, because the ground also changes from one place to the next.
Without any repeated measurement, take their value as the largest error that is possible.

Values
------

``summary`` gives the median, the quartiles and two deviations. The robust one does not change with a few wrong values, so if
the usual one is much larger, look for them.

.. code-block:: pycon

   >>> stats.summary_.loc["resistivity", ["count", "median", "robust_deviation"]].round(0)
   count               367.0
   median              121.0
   robust_deviation     66.0
   Name: resistivity, dtype: float64
   >>> stats.table("distribution")["closest"]
   shape
   normal       False
   lognormal     True
   Name: closest, dtype: bool

The logarithms of these resistivities are closer to a normal distribution than the resistivities. This is usual, and it is why
the methods of WATex work with logarithms.

.. figure:: /images/user_guide/statistics_values.png
   :alt: Histogram of the resistivities with two rounded tops, and one box for each pseudo-depth.
   :align: center
   :width: 95%

   Left: the histogram, before the correction. Right: one box for each pseudo-depth.

Two groups in a histogram are often two rocks. The boxes show the layers: the resistivity rises with the depth, and the
boxes of the middle are long because the conductive body is in one part of the line only.

Space
-----

The variogram gives the difference between two measurements of the same depth, against their distance. It starts at the noise,
called the nugget, and rises until the *range*, where two places have nothing in common. WATex uses the robust form of Cressie
and Hawkins [#cressie]_.

.. figure:: /images/user_guide/statistics_space.png
   :alt: A variogram that rises from zero, and a pseudosection colored by the difference from the neighbours.
   :align: center
   :width: 95%

   Left: the variogram starts near 0, so the ground is stronger than the noise. Right: the difference between each measurement
   and its neighbours, before the correction.

If the variogram starts high, two places side by side are as different as two far ones. The noise then hides the ground. On the
map, a dark diagonal is an electrode, a dark bottom is a weak signal, and a dark column is a limit in the ground.

``trend`` gives the change along the line, with an interval that a few errors do not move.

Work in the field
-----------------

``coverage`` counts what was measured, used and missing at each depth. A place is missing if the same array was measured before
and after it, but not there. For a sounding, the table has one row for each decade of AB/2.

.. code-block:: pycon

   >>> coverage = stats.table("coverage")
   >>> int(coverage["measured"].sum()), int(coverage["used"].sum()), int(coverage["missing"].sum())
   (442, 367, 0)

If the file has them, WATex also reads what the instrument wrote: ``current`` (mA), ``voltage`` (mV), ``deviation`` (%),
``stack``, ``contact`` (kohm) and ``date``. The files of a Syscal do, and so can a table with columns of these names. The view
``instrument`` compares them with usual limits, and ``progress`` gives the speed of each day and its longest stop. For
recordings of SSIP, ``recordings`` gives the current of each one, and how far its repeats are from each other.

Several frequencies
-------------------

The phase of a ground changes slowly with the frequency. In this figure, noise was added at 50 Hz only.

.. figure:: /images/user_guide/statistics_frequencies.png
   :alt: Phase against frequency with a wide band at 50 Hz, and the principal components.
   :align: center
   :width: 100%

   Left: the phase of each frequency. Middle: the shapes that make the spectra. Right: the place of each measurement on the
   first two shapes.

At 50 Hz, nine tenths of the phases spread over 18 mrad, against 1 to 2 mrad at the others. The first principal component
holds 94 percent of the differences and is a peak at 50 Hz: almost all that changes from one spectrum to the next is this noise.
When it is the ground that changes along the line, the first shape is smooth. ``by_frequency`` gives the same in numbers.

Before and after
----------------

With a processor, two more views compare the data before the first step and after the last one.

.. code-block:: pycon

   >>> changes = stats.table("changes").loc["resistivity"]
   >>> changes[["count", "median", "difference_percent", "suspicious"]].round(1)
           count  median  difference_percent  suspicious
   state
   before  442.0   128.3                 7.1        19.0
   after   367.0   121.3                 5.4         0.0

.. figure:: /images/user_guide/statistics_before_and_after.png
   :alt: Cumulative curves of the resistivity and of the difference from the neighbours, before and after.
   :align: center
   :width: 95%

   Left: the resistivities almost do not change. Right: the differences from the neighbours are smaller.

This is what a good correction does. If the median moves much, the steps remove a part of the ground.

All the views
-------------

``available`` lists the tables and figures that fit your data, with their options.

.. code-block:: pycon

   >>> views = stats.available()
   >>> views.loc["share_kept", ["makes", "group", "title"]].tolist()
   ['figure', 'Quality', 'Share kept by a limit']
   >>> axes = stats.plot("cross_plot", x="geometric_factor", y="neighbours")

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Group
     - Tables
     - Figures
   * - Values
     - ``summary``, ``groups``, ``distribution``
     - ``histogram``, ``boxes``, ``cumulative``, ``quantiles``
   * - Quality
     - ``quality``, ``outliers``, ``outlier_methods``, ``repeats``, ``repeat_pairs``, ``error_model``, ``limits_kept``,
       ``by_frequency``
     - ``score``, ``suspects``, ``repeat_plot``, ``error_plot``, ``share_kept``, ``frequency_plot``
   * - Operation
     - ``electrodes``, ``coverage``, ``instrument``, ``progress``, ``recordings``, ``decay_windows``
     - ``electrode_plot``, ``coverage_map``, ``instrument_plot``, ``progress_plot``, ``recording_plot``, ``decays``
   * - Space
     - ``variogram``, ``trend``
     - ``variogram_plot``, ``trend_plot``, ``quality_map``
   * - Relations
     - ``correlations``, ``changes``, ``components``
     - ``correlation_map``, ``cross_plot``, ``before_after``, ``component_plot``

The texts of the figures are in French after ``wx.set_plot_style(language="fr")``.

.. rubric:: References

.. [#tso] The error of the measurements depends on their electrodes:

.. paper:: Tso et al. (2017)
   :doi: 10.1016/j.jappgeo.2017.09.009

   Tso, C.-H. M., Kuras, O., Wilkinson, P. B., Uhlemann, S., Chambers, J. E., Meldrum, P. I., Graham, J., Sherlock, E. F.,
   Binley, A. (2017). Improved characterisation and modelling of measurement errors in electrical resistivity tomography (ERT)
   surveys. *Journal of Applied Geophysics*, **146**, 103–119.

.. [#cressie] The variogram that resists errors:

.. paper:: Cressie and Hawkins (1980)
   :doi: 10.1007/BF01035243

   Cressie, N., Hawkins, D. M. (1980). Robust estimation of the variogram: I. *Journal of the International Association for
   Mathematical Geology*, **12**, 115–125.

.. code-dropdown:: /../scripts/generate_user_guide_statistics.py
   :language: python
   :title: View the script of the figures on this page
