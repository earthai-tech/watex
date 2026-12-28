.. _guide-target:

Leachate in a landfill, from two properties
===========================================

Leachate has a low resistivity, but so does clay. The section of :ref:`ERT <guide-ert>` shows both in blue, and :ref:`MADF <guide-madf>` calls both unusual.
In a waste, leachate is often polarized too, and most of the ground around it is less. :class:`~watex.TargetSection` reads the resistivity and the chargeability of
each block together, and draws where both agree. It works for any other target that two properties describe.

.. figure:: /images/user_guide/target_limits.png
   :alt: Resistivity with two conductors, chargeability with two polarized zones, and the score with the only zone that has both.
   :align: center
   :width: 100%

   A simulated landfill. The resistivity shows the leachate and the clay. The chargeability shows the leachate and buried metal. Only the leachate has
   both, and the last section keeps it. The dashed frames are the true places.

The method comes from three studies of landfills in Italy. They group the blocks that are alike, then learn from the wells:

.. paper:: Piegari et al. (2023)
   :doi: 10.1016/j.wasman.2022.12.015

   Piegari, E., De Donno, G., Melegari, D., Paoletti, V. (2023). A machine learning-based approach for mapping leachate contamination using geoelectrical methods.
   *Waste Management*, **157**, 121-129.

.. paper:: De Donno et al. (2025)
   :doi: 10.1016/j.wasman.2025.01.034

   De Donno, G., Melegari, D., Paoletti, V., Piegari, E. (2025). An integrated study of hard and soft cluster analyses for detecting leachate in a MSW landfill site using
   geoelectrical data. *Waste Management*, **195**, 22-31.

.. paper:: De Donno et al. (2026)
   :doi: 10.1016/j.wasman.2026.115630

   De Donno, G., Melegari, D., Piegari, E. (2026). Well-constrained LDA and SVM classification of ERT/IP data for leachate mapping in urban landfills.
   *Waste Management*, **222**, 115630.

Find the leachate
-----------------

The waste is 18 m thick. The leachate has 3 ohm.m and 40 mV/V, the clay 5 ohm.m and 5 mV/V, and the metal 25 ohm.m and 60 mV/V:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=48, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho, m = mesh.fill(250), mesh.fill(3)
   >>> waste = mesh.box(depth=(0, 18))
   >>> rho[waste], m[waste] = 25, 8
   >>> leachate = mesh.box(x=(40, 75), depth=(6, 16))
   >>> clay = mesh.box(x=(110, 145), depth=(5, 14))
   >>> metal = mesh.box(x=(175, 200), depth=(4, 12))
   >>> rho[leachate], m[leachate] = 3, 40
   >>> rho[clay], m[clay] = 5, 5
   >>> m[metal] = 60
   >>> line = wx.Ground2D(mesh, rho, chargeability=m).simulate(plan, random_state=0)
   >>> ip = wx.IP().fit(line)
   >>> found = wx.TargetSection().fit(ip)
   >>> found.n_zones_
   1
   >>> found.zones_[["x_from", "x_to", "depth_from", "depth_to"]].round(0)
         x_from  x_to  depth_from  depth_to
   zone
   1       41.0  74.0         6.0      18.0

There is one zone, at the right place, and neither the clay nor the metal. ``found.plot("all")`` draws the first figure of this page.

The usual limits of leachate are a resistivity below 10 ohm.m and a chargeability above 10 mV/V. The three studies found 1.5 to 5 ohm.m and 10 to 70 mV/V, and an inversion makes
a body look less extreme than it is. **Your site has its own values.** Look at the two sections first, then give your limits. ``None`` is no limit:

.. code-block:: pycon

   >>> own = wx.TargetSection(resistivity=(None, 8), polarization=(15, None)).fit(ip)
   >>> own.n_found_ < found.n_found_
   True

With a phase instead of a chargeability, ``polarization`` is its size in mrad, and you must give the limits.

The score
---------

The score of a block says how well its weakest property follows the limits. With the resistivity :math:`\rho` below the limit :math:`\rho_t` and the
chargeability :math:`m` above :math:`m_t`:

.. math::
   :label: eq-target-score

   S = \min \left[ \frac{1}{1 + (\rho / \rho_t)^{p}}, \; \frac{1}{1 + (m_t / m)^{p}} \right], \qquad p = \frac{10}{\ln 10} = 4.34

It is 0.5 at the limit, and 0.95 when the value is twice better than the limit. A block belongs to the target above ``threshold``, which is 0.5. **The score is not a probability**: 0.8 does not mean 8 chances in 10.

.. _guide-target-wells:

Learn from the wells
--------------------

Wells with a known level of leachate are better than limits from a book. Write one row for each part of a well, with ``target`` 1 where the leachate is, and 0 where it is not:

.. code-block:: pycon

   >>> import pandas as pd
   >>> wells = pd.DataFrame(
   ...     [
   ...         ("P1", 55, 0, 6, 0), ("P1", 55, 6, 16, 1), ("P1", 55, 16, 22, 0),
   ...         ("P2", 70, 0, 6, 0), ("P2", 70, 6, 16, 1), ("P2", 70, 16, 20, 0),
   ...         ("P3", 128, 0, 20, 0),
   ...         ("P4", 90, 0, 18, 0),
   ...     ],
   ...     columns=["site", "x", "top", "bottom", "target"],
   ... )
   >>> learned = wx.TargetSection().fit(ip, wells=wells)
   >>> learned.n_zones_
   1

A support vector machine (SVM) finds the border between the two states of the wells, from the logarithms of the properties. The limits are not used any more. ``rule="lda"``
takes a straight border instead, with a linear discriminant analysis.

.. figure:: /images/user_guide/target_wells.png
   :alt: Score with four wells. Crosses cover the metal and the bottom of the leachate.
   :align: center
   :width: 100%

   The wells are red where they met leachate. The crosses are the blocks that look like nothing that a well met.

The crosses are important. No well went through the metal, so the wells can not say what it is: these blocks are not decided, and ``known`` is False in
``table_``. A cross is a good place for the next well. The clay is not marked, because P3 met it.

Is the answer good?
~~~~~~~~~~~~~~~~~~~

:meth:`~watex.TargetSection.check_wells` hides each well in turn. The others learn, and predict it:

.. code-block:: pycon

   >>> check = learned.check_wells()
   >>> check[["points", "real", "found", "false_alarms", "not_decided"]].astype(int)
         points  real  found  false_alarms  not_decided
   well
   P1        14     6      6             1            1
   P2        14     6      6             2            0
   P3         7     0      0             0            3
   P4        14     0      0             0            0
   >>> check[["right", "right_resistivity"]].round(0)
         right  right_resistivity
   well
   P1     93.0               86.0
   P2     86.0               86.0
   P3    100.0               43.0
   P4    100.0              100.0

The last column is the same test with the resistivity alone. It is wrong on more than half of P3, the well in the clay, because the resistivity can not know the difference. ``check.attrs`` has the recall, the precision and the accuracy of all the wells together.

The blocks of one well are alike. A test that hides some blocks of a well, and learns from the others, gives a number that is too good. This one hides whole wells. With three
or four wells it says if the answer is good or bad, and not more.

Without learning from them, compare the limits with the wells: ``found.check_wells(wells)``.

Types of ground
---------------

With ``method="types"``, the blocks that are alike are joined first, with fuzzy c-means. Then the types whose center is inside the limits are the target:

.. code-block:: pycon

   >>> types = wx.TargetSection(method="types", random_state=0).fit(ip)
   >>> types.types_[["resistivity", "chargeability", "target"]].round(0).head(4)
         resistivity  chargeability  target
   type
   1             4.0           37.0    True
   2             7.0            6.0   False
   3            10.0           17.0    True
   4            23.0           42.0   False

.. figure:: /images/user_guide/target_types.png
   :alt: Eight types of ground in colors, above the score of the leachate.
   :align: center
   :width: 100%

   Eight types of ground, named by their mean resistivity, and the score of the leachate.

Type 1 is the leachate, type 2 the clay, type 3 the border of the leachate, and type 4 the metal. A block can belong to several types, and ``membership`` says how much it belongs to the
main one. Use this view to understand a ground that you do not know, or to choose your limits. To only find the leachate, the limits did as well: see below.

.. _guide-target-chance:

How sure is the zone
--------------------

The section is only one of those that explain the data. ``explore`` finds others, each with its own resistivity and its own polarization. Give them to ``TargetSection``, and it looks for the target in each one:

.. code-block:: pycon

   >>> ip = ip.explore(40, random_state=0)
   >>> sure = wx.TargetSection().fit(ip)
   >>> sure.area_.round(-1).astype(int)
         found  low  median  high
   line
   line    440  280     310   380

``area_`` is the area of the leachate under the line (m2): on the best section, then its range. The true one is 350 m2. The best section is smooth, so it can be outside of the range, as here. The column ``chance`` of ``table_`` is the part of the sections where a block is found, and
``sure.plot(["score", "chance"])`` draws it:

.. figure:: /images/user_guide/target_chance.png
   :alt: The score of the leachate, and its chance, which is high in the middle and lower at the borders.
   :align: center
   :width: 100%

   The middle of the leachate is there in almost all the sections. Its borders are not sure.

We compared the chance with the truth on 16 simulated landfills:

.. list-table::
   :header-rows: 1
   :widths: 34 22 44

   * - Chance
     - Blocks
     - Part that is really leachate
   * - above 90 %
     - 131
     - 100 %
   * - 70 to 90 %
     - 74
     - 86 %
   * - 50 to 70 %
     - 62
     - 82 %
   * - 30 to 50 %
     - 78
     - 76 %
   * - 10 to 30 %
     - 144
     - 29 %
   * - 0.1 to 10 %
     - 742
     - 3 %
   * - almost 0
     - 5073
     - less than 1 %

So a high chance can be trusted, and a middle one is careful: **30 percent already deserves a well.** In four of these landfills the best section showed no leachate at all, and the chance still showed its place.
The true area was inside the range in 11 landfills of 16, and larger than the range in the 5 others. Smooth sections make a body weaker than it is, so read ``high`` as a value that the truth can pass.

.. _guide-target-test:

Which way to choose
-------------------

We tested the ways on 48 simulated landfills, with other places, sizes and values each time. Eight of them have no leachate. The settings were chosen before, on other landfills:

.. list-table::
   :header-rows: 1
   :widths: 30 14 14 14 28

   * - Way
     - Leachate that is marked
     - Marked ground that is leachate
     - Clay that is marked
     - What to know
   * - Resistivity alone, below 10 ohm.m
     - 73 %
     - 64 %
     - 42 %
     - It also marks 5 of the 8 landfills without leachate
   * - Both limits, the usual way
     - 69 %
     - 75 %
     - 0 %
     - It misses 4 leachates of 40, mostly small or deep. No false one
   * - ``method="types"``
     - 62 %
     - 64 %
     - 0 %
     - It misses 7 leachates of 40
   * - Three wells
     - 84 %
     - 80 %
     - 4 %
     - One well is in the leachate, the two others are at random
   * - Three wells, ``rule="lda"``
     - 86 %
     - 72 %
     - 6 %
     - A straight border takes more of the other ground
   * - Five wells
     - 86 %
     - 79 %
     - 4 %
     - More wells at random bring little

So use the limits first, and the wells as soon as one of them met leachate and another one did not. The leachate and the clay of these tests were made from the values of the
studies above, so the numbers are for a comparison of the ways, and not a promise for your site.

Several lines
-------------

Give a name to each line. The limits, the types or the wells are then the same for all of them:

.. code-block:: pycon

   >>> both = wx.TargetSection().fit({"L1": ip, "L2": ip})
   >>> both.zones_[["line", "x_from", "x_to"]].round(0)
        line  x_from  x_to
   zone
   1      L1    41.0  74.0
   2      L2    41.0  74.0

The wells then need a column ``line``. ``both.plot(line="L2")`` draws one line. ``learned.predict(other)`` uses the wells of one line on another one of the same site. Do not use the wells of another
landfill: its waste, its water and its age are not the same.

For the volume, invert the lines together with :class:`~watex.IP3D`, and give the same limits to :class:`~watex.TargetBodies`.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - Option
     - Default
     - When to change it
   * - ``resistivity``, ``polarization``
     - those of ``target``
     - As soon as you know your site
   * - ``threshold``
     - 0.5
     - Less to miss less leachate, more to have fewer false zones
   * - ``method``
     - ``"limits"``
     - ``"types"`` to see the types of ground
   * - ``n_types``
     - 8
     - More for a ground with many materials. With 4, a small body is lost in a larger type
   * - ``rule``
     - ``"svm"``
     - ``"lda"`` for a straight border between the two states of the wells, as in De Donno et al. (2026)
   * - ``fuzziness``
     - 1.5
     - 2 for types that overlap more

Limits
------

- **A clay as polarized as the leachate looks the same.** With such a clay, neither the limits nor the wells separate them. Only a well can.
- **The waste can be polarized everywhere.** On the three lines of the real landfill of :ref:`guide-water-content-real`, all the blocks were above 10 mV/V, also under the waste. There, the lower limit of the polarization
  removes nothing, and only the resistivity decides. Look at the values of your line first, and choose your own limits.
- Metal, such as a sheet or a pipe near the line, changes the chargeability around it. Keep the line away from it when you can.
- The polarization is less sure than the resistivity. Look at ``ip.plot("ip_misfit")`` before you believe a zone, and at ``ip.plot("coverage")`` for its depth.
- Dry waste and gas are resistive. This method does not look for them.
- A zone is where the two properties agree. Only a well or an excavation says that it is leachate.

Complete script for your data
-----------------------------

This script reads one line or more, with or without wells, and writes the tables and the figures: ``python study_target.py line1.dat line2.dat --wells wells.csv``.
Without files, it uses the ground of this page.

.. code-dropdown:: /../scripts/study_target.py
   :language: python
   :title: View the script: study_target.py

.. code-dropdown:: /../scripts/check_target_range.py
   :language: python
   :title: View the script that tests the chance

.. code-dropdown:: /../scripts/generate_user_guide_target.py
   :language: python
   :title: View the script of the figures on this page
