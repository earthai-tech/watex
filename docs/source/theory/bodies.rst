.. _theory-bodies:

Volume and tonnage of a body
============================

A block of the ground has one resistivity and one chargeability in each cell. A mine or a quarry wants a volume, and a driller wants a place. This
page explains how :class:`~watex.TargetBodies` goes from the first to the others, and how far the numbers can be trusted.

A limit and its effect
----------------------

A body is made of the cells between the limits that you choose, such as a chargeability over 25 mV/V. The ground has a sharp body, and the inversion gives a
gradual one, so the size depends on the limit:

.. figure:: /images/theory/limit_of_a_body.png
   :alt: A true body of 80 m, and the chargeability found, with its width for three limits.
   :align: center
   :width: 85%

   A simulated body of 60 mV/V, 80 m wide, 52 m under the ground. Its width goes from 45 to 107 m, with the limit.

The best limit here is about 23 mV/V, under the middle between the body and the background, which is 32. In a real ground the true value of the body is unknown, and a small or
deep body looks weaker, so no rule gives the limit. A volume changes in the three directions at once. In the :ref:`tutorial on ore <tutorial-ore-model>`, it goes from
850,000 to 130,000 m³ when the limit goes from 20 to 40 mV/V.

Chance of each cell
-------------------

The value of a cell is not exact. If :math:`v` is its value, with an error :math:`s` that grows with the distance to the lines, the chance to be between the limits
:math:`a` and :math:`b` is

.. math::
   :label: eq-cell-chance

   P = \Phi\!\left( \frac{b - v}{s} \right)
   - \Phi\!\left( \frac{a - v}{s} \right)

where :math:`\Phi` is the normal distribution. The resistivity enters with its logarithm. With two rules, such as polarized **and** resistive, the chances are multiplied, as if
the two errors had no link. The cells whose chance is at least ``min_chance``, and which touch each other by a face, make one body.

The volume is the number of its cells times the volume of a cell, and the tonnage is

.. math::
   :label: eq-tonnage

   T = V \, d

with the density :math:`d` in t/m³. These are tonnes of rock. The grade of the ore is not in any electrical measurement.

Interval of the volume
----------------------

Errors of neighboring cells are alike, so adding them one by one would give an interval that is much too narrow. WATex draws many possible blocks instead, whose errors change slowly in
space, measures the body in each one, and keeps the interval of 90 percent: ``volume_low`` and ``volume_high``.

.. important::

   This interval holds the doubt between the lines, and limits that are wrong by at most ``limit_factor``, 1.5 by default. It does not hold a worse limit, nor the choice of the inversion. With the same limits, the ore of the tutorial has 470,000 m³
   with a smooth inversion and 1,300,000 m³ with a sharp one. The true volume, 710,000 m³ down to 100 m, is between the two. Change both before you write a number.

Boreholes reduce the largest doubt. With the depth ``top`` where each one met the target, WATex tries 80 limits of the resistivity, and compares the depth that each gives with
the true ones. The best limit is kept, and the others stay in the interval, with a weight that falls with their error. A borehole that did not meet the target counts
too.

.. _theory-quarry:

Rock of a quarry
----------------

A quarry has a simpler shape than an ore: one surface, where the good rock begins. :class:`~watex.QuarryEstimate` uses this. It estimates the depth :math:`T` of the surface in each
column of the block, and not the chance of each cell. No limit of resistivity has to be chosen.

**From the sections to a depth.** In each column, WATex reads where the resistivity has made half of its rise, from its lowest value to that of the rock. The section is gradual, so this depth is
biased. A linear rule corrects it, with seven readings :math:`c_k`: how fast the resistivity rises, how large the contrast is, how deep the rock is for this line, and so on:

.. math::
   :label: eq-rock-depth

   \ln T = \ln T_0 + w_0 + \sum_{k=1}^{7} w_k \, c_k + s + e

All the readings are ratios, so that the rule holds for lines of any length. The weights :math:`w` come from 160 simulated quarries, whose true surface is known. They have two to six lines, two arrays,
soils of 50 to 3000 ohm.m, and a contact that is sharp or gradual. What the rule can not explain has two parts: an error :math:`s` that a whole site shares, and an error :math:`e` that
changes slowly from place to place, and grows with the distance to the lines.

**With the boreholes.** Each borehole gives :math:`T` at its place, within 5 percent. The two errors are correlated from one place to another, so a borehole corrects its neighbors
too: this is :term:`kriging`. When the boreholes are farther from the rule than expected, the doubt grows in the whole site. A borehole that met no good rock counts as :math:`T` deeper than its
bottom.

**From the surface to the volume.** WATex draws :math:`N` surfaces :math:`T_i` that agree with all this, 400 by default, and digs the same pit, of depth :math:`F(x, y)`, in each one:

.. math::
   :label: eq-quarry-volume

   V_i = (1 - g_i) \sum_{x, y} \max\left( F - T_i, \; 0 \right) a^2

where :math:`a` is the side of a cell (m), and :math:`g_i` the part that can not be sold. The numbers P95, P50 and P5 are the volumes that 95, 50 and 5 percent of the :math:`V_i` reach.

**Next borehole.** The best place is the one whose depth of rock tells most about the volume. In the 400 surfaces, WATex computes the correlation of the depth at each place with the volume, and
chooses

.. math::
   :label: eq-next-borehole

   x_1 = \arg\max_x \left| \rho \left( \ln T(x), \; V \right) \right|, \qquad
   \sigma_1 = \sigma_0 \sqrt{1 - \rho^2(x_1)}

where :math:`\sigma_0` and :math:`\sigma_1` are the doubt on the volume before and after this borehole. Then it takes out of the volume and of the depths what :math:`x_1` explains, and starts again. So
two boreholes never bring the same information, and the curve of :math:`\sigma` shows when to stop.

**Test of the range.** A range of 90 percent must hold the true volume in about 90 sites of 100: more would mean a range that is too wide to be useful, and less a false promise.
It was tested on 120 other simulated quarries. In 60 of them, the ground is unlike the lesson: the rock is rough and fractured, and there are boulders over it.

.. list-table:: Sites whose true volume is inside the range of 90 percent, and usual half width of the range
   :header-rows: 1
   :widths: 24 19 19 19 19

   * - Boreholes
     - Ground like the lesson
     - Half width
     - Fractured and rough rock
     - Half width
   * - 0
     - 100 %
     - 86 %
     - 98 %
     - 85 %
   * - 2
     - 97 %
     - 37 %
     - 93 %
     - 49 %
   * - 4
     - 92 %
     - 25 %
     - 88 %
     - 35 %
   * - 8
     - 93 %
     - 14 %
     - 78 %
     - 21 %
   * - 16
     - 97 %
     - 8 %
     - 82 %
     - 12 %

In a usual ground, the promise holds. In a rough and fractured rock with many boreholes, the range is still a little too narrow: read it as 80 percent. WATex compares the readings of the site
with those of the lesson, makes the range wider when they differ, and says it in ``fit_log_``.

.. code-dropdown:: /../scripts/learn_rock_top.py
   :language: python
   :title: View the script that learns the rule and tests it

Body that does not exist
------------------------

Under the ends of the lines and below the last measurement, the values are only the smoothest guess. A body there can fit the limits without any data. The column ``measured`` is the part
of the cells that the measurements reach. In the tutorial, the true ore has 100 percent, and a false body beside the graphite less than 1. Under 50 percent, the log warns.

Borehole across the body
------------------------

A vertical borehole can follow the side of a steep body, or miss it. :meth:`~watex.TargetBodies.plan_holes` works in three steps:

1. The spread of the cells on the map gives the long direction of the body. The borehole goes across it. If the body is about as wide as long, the borehole is vertical.
2. In each layer, the middle of the cells is found. A straight line through these middles says to which side the body goes down.
3. The borehole starts on this side, with the dip that you choose, and passes through the center of the body. It ends 15 percent after the last cell.

The azimuth is counted from the north of the coordinates, toward the east, and the dip from the horizontal. In the tutorial, the borehole should enter the ore after 32 m and leave
it after 83 m. In the true ground, it does so after 35 and 82 m. A body with several branches, or a fold, has no single dip: draw the borehole on the figure before you trust it.

.. code-dropdown:: /../scripts/generate_theory_ore.py
   :language: python
   :title: View the script of the figure on this page
