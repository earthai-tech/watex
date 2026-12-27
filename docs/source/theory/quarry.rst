.. _theory-quarry:

Rock volume of a quarry
=======================

The good rock of a quarry has a simple shape: it begins at one surface and continues down. :class:`~watex.QuarryEstimate` finds the depth :math:`T(x, y)` of this surface,
then the volume over the floor of the pit. The depth is not known exactly anywhere, so the answer is a range. This page gives each step from the sections to this range.

Two assumptions carry the method. The good rock is more resistive than the ground over it, and it stays good down to the floor. If the second one is wrong, only a borehole shows it.

From the sections to a depth
----------------------------

In each column of the block, WATex reads the depth :math:`T_0` where the resistivity has made half of its rise, on a logarithmic scale:

.. math::
   :label: eq-half-rise

   \ln \rho(T_0) = \tfrac{1}{2} \left( \ln \rho_{\min} + \ln \rho_r \right)

where :math:`\rho_{\min}` is the lowest value of the column, and :math:`\rho_r` that of the rock in the whole site. A resistive soil at the surface is over this lowest value, so it is not taken
for the rock. Chambers and others (2012) also read the bedrock from the shape of the rise, at its steepest point, and were within 0.2 m of the boreholes on average, under up to 4 m of sand and gravel.

A section is smooth where the ground is sharp, so :math:`T_0` is biased. A linear rule corrects it:

.. math::
   :label: eq-rock-depth

   \ln T = \mu + \varepsilon, \qquad \mu = \ln T_0 + w_0 + \sum_{k=1}^{7} w_k \, c_k

.. list-table:: The seven readings of a column, and their weights. The constant is :math:`w_0 = 0.048`
   :header-rows: 1
   :widths: 24 60 16

   * - Reading :math:`c_k`
     - What it says
     - Weight
   * - :math:`\ln (T_{35} / T_0)`
     - Depth of 35 percent of the rise: how gradual the top of the rise is
     - -0.486
   * - :math:`\ln (T_{65} / T_0)`
     - Depth of 65 percent of the rise: the same for its bottom
     - 0.660
   * - :math:`\ln (T_s / T_0)`
     - Depth :math:`T_s` of the steepest rise
     - 0.033
   * - :math:`\ln (\rho_r / \rho_{\min})`
     - Contrast of the rock with the ground over it
     - -0.075
   * - :math:`\overline{\ln \rho} - \ln \rho_{\min}`
     - Mean of the upper half of the column, which a resistive soil makes larger
     - -0.071
   * - :math:`\ln (T_0 / z_{\max})`
     - Depth of the rock, against the depth :math:`z_{\max}` that the lines reach
     - 0.119
   * - 1 or 0
     - 1 if the rise does not end before the last cell
     - -0.105

The readings are ratios, so the rule holds for lines of any length. The weights come from a regression on 160 simulated quarries whose true surface is known. They have two to six lines, two arrays, soils of
50 to 3000 ohm.m, and a contact that is sharp or gradual. A reading outside of those of the lesson is brought back to its limit.

Doubt of the rule
-----------------

The error :math:`\varepsilon` has two parts. A whole site can be too deep or too shallow, and each place has its own error, close to that of its neighbors. Between two places at a distance :math:`h_{ij}`,
the covariance is

.. math::
   :label: eq-quarry-covariance

   C_{ij} = \tau_s^2 + \tau_p^2 \, q_i \, q_j \, e^{-h_{ij} / r}, \qquad q_i = \sqrt{1 + 10 \, \delta_i^2}

- :math:`\tau_s^2 = 0.06` is the part of the site, and :math:`\tau_p^2 = 0.13` that of the place;
- :math:`\delta_i` is the doubt on :math:`\ln \rho` in the block, which grows with the distance to the lines;
- :math:`r = 1.6 \, L / (1 + 10 \, u)` is the distance of correlation, with the size :math:`L` of the site and the part :math:`u` of its columns that do not look like the lesson.

The two variances, the 10 of :math:`q_i` and the 1.6 explain the errors of the 160 quarries best, by maximum likelihood. Then :math:`\tau_p^2` was raised by 30 percent, because the most likely value gave a range a little too narrow. The
10 of :math:`u` was chosen on 40 other quarries, with a fractured rock, where a borehole says less about its neighbors. On a line and without borehole,
the doubt is :math:`\sqrt{0.06 + 0.13} = 0.44` on :math:`\ln T`: the usual error is a factor of 1.5, and one place of seven is wrong by a factor of 2 or more. This is why a quarry needs boreholes.

Correction by the boreholes
---------------------------

Let :math:`\mathbf{z}` be the logarithms of the depths found by :math:`n` boreholes, each one within 5 percent, and :math:`h` their places. The covariance of what they measure is
:math:`\mathbf{K} = \mathbf{C}_{hh} + 0.05^2 \, \mathbf{I}`. The best depth everywhere, and what is left of its covariance, are those of simple :term:`kriging` (Matheron, 1963):

.. math::
   :label: eq-quarry-kriging

   \hat{\boldsymbol{\mu}} = \boldsymbol{\mu} + \mathbf{C}_{\cdot h} \, \mathbf{K}^{-1} (\mathbf{z} - \boldsymbol{\mu}_h), \qquad
   \hat{\mathbf{C}} = \lambda^2 \left( \mathbf{C} - \mathbf{C}_{\cdot h} \, \mathbf{K}^{-1} \, \mathbf{C}_{h \cdot} \right)

Each borehole moves the surface around it, and the part :math:`\tau_s^2` lets it move the whole site. Kriging alone would be too sure of itself: its doubt depends on where the boreholes are, and not on what they find.
The factor :math:`\lambda` corrects this. It is unknown, so it has a distribution (Kitanidis, 1986; Handcock and Stein, 1993):

.. math::
   :label: eq-quarry-scale

   \lambda^2 \sim \frac{8 + Q}{\chi^2_{8 + n}}, \qquad
   Q = (\mathbf{z} - \boldsymbol{\mu}_h)^{\mathsf{T}} \, \mathbf{K}^{-1} \, (\mathbf{z} - \boldsymbol{\mu}_h)

:math:`Q` is about :math:`n` when the boreholes are as far from the rule as expected. When they are farther, :math:`Q` is larger, and so is the doubt in the whole site. The number 8 is the weight of the lesson, in boreholes.

A borehole that stopped at a depth :math:`B` without good rock is not thrown away. It says :math:`T > B`, so its value is drawn from the normal distribution cut at :math:`\ln B` (Robert, 1995).

From the surface to the volume
------------------------------

The pit goes down to its floor :math:`F_0`, but its sides have a slope :math:`\beta`, and a strip :math:`b` along the edge of the permit stays untouched. At a distance :math:`D` from this edge, its depth is

.. math::
   :label: eq-quarry-pit

   F = \min \left( F_0, \; \max (D - b, \, 0) \tan \beta \right)

WATex draws :math:`N = 400` surfaces :math:`T_i` from the distribution above, and digs the same pit in each one:

.. math::
   :label: eq-quarry-volume

   V_i = (1 - g_i) \, a^2 \sum_{x, y} \max \left( F - T_i, \, 0 \right), \qquad W_i = d_i \, V_i

where :math:`a` is the side of a cell (m), :math:`g_i` the part that can not be sold, and :math:`d_i` the density (t/m³). Both are drawn between the two values that you give. The ground to take away is the sum of :math:`T_i` over the
cells where the pit reaches the rock.

P95, P50 and P5 are the volumes that 95, 50 and 5 percent of the :math:`V_i` reach. Two shortcuts would give wrong numbers:

- **One mean surface.** It has one volume and no doubt. It is also biased where the rock is close to the floor, because a rock under the floor counts as zero and never as a negative volume.
- **Errors without link.** If each cell had its own error, the errors would cancel in the sum. The variance of the volume holds the covariance of each pair of cells, and this is where the doubt is.

.. figure:: /images/theory/surfaces_of_a_quarry.png
   :alt: Left, possible surfaces of the rock that meet at a borehole. Right, a wide histogram of the volume, and a narrow one when the errors have no link.
   :align: center
   :width: 100%

   The simulated quarry of :ref:`guide-quarry`, with five boreholes. Left: all the surfaces pass near the borehole and spread away from it. Right: the same depths in each place, with and without their link.

In this quarry, the range goes from 40,000 to 53,000 m³. Without the link, it would go from 46,400 to 48,300 m³, seven times narrower. The true volume, 46,800 m³, is in both here, but the second one promises a precision that
nobody has.

Place of the next borehole
--------------------------

The best place is the one whose depth of rock tells most about the volume. WATex computes in the :math:`N` surfaces the correlation :math:`\rho` of both, and chooses

.. math::
   :label: eq-next-borehole

   x_1 = \arg\max_x \left| \rho \left( \ln T(x), \; V \right) \right|, \qquad
   \sigma_1 = \sigma_0 \sqrt{1 - \rho^2(x_1)}

where :math:`\sigma_0` and :math:`\sigma_1` are the doubt on the volume before and after this borehole. It then takes out of :math:`V` and of all the depths what :math:`x_1` explains, and starts again. After :math:`m` boreholes,

.. math::
   :label: eq-many-boreholes

   \sigma_m = \sigma_0 \prod_{j=1}^{m} \sqrt{1 - \rho_j^2}

with the correlations :math:`\rho_j` of what was left. Two boreholes never bring the same information, and the curve of :math:`\sigma_m` shows when to stop. Eidsvik and Ellefmo (2013) compare such a gain with the price of the
boreholes. These :math:`\sigma_m` are a forecast: they suppose that the link is a straight line, and that the boreholes find what the model expects.

What the range holds
--------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - In the range
     - Not in the range
   * - The error of the depth read on the sections
     - A weathered or clay layer inside the rock: give it in ``waste``
   * - The ground between the lines and between the boreholes
     - A part of the permit without lines: ``fit_log_`` gives its size
   * - The depth of each borehole, within 5 percent
     - A borehole at wrong coordinates, or a "good rock" that is a boulder
   * - The density and the waste, between your two values
     - Losses of the blasts, stability of the walls, water, and price

.. _theory-quarry-test:

Test of the range
-----------------

A range of 90 percent must hold the true volume in about 90 sites of 100, and be as narrow as possible under this condition (Gneiting and others, 2007). It was tested on 120 simulated quarries that did not teach the rule. In 60 of them,
the ground is unlike the lesson: the rock is rough and fractured, and there are boulders over it.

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

With 60 sites in each group, a number of this table is itself known within about 8 percent. In a usual ground, the promise holds. In a rough and fractured rock with many boreholes, the range is too narrow: read it as 80 percent.
No real quarry has been compared yet.

References
----------

The rock under loose ground, read from the shape of the rise and checked with boreholes:

.. paper:: Chambers et al. (2012)
   :doi: 10.1016/j.geomorph.2012.03.034

   Chambers, J. E., Wilkinson, P. B., Wardrop, D., Hameed, A., Hill, I., Jeffrey, C., Loke, M. H., Meldrum, P. I., Kuras, O., Cave, M., Gunn, D. A. (2012). Bedrock detection beneath river terrace deposits using
   three-dimensional electrical resistivity tomography. *Geomorphology*, **177-178**, 17-25.

Kriging:

.. paper:: Matheron (1963)
   :doi: 10.2113/gsecongeo.58.8.1246

   Matheron, G. (1963). Principles of geostatistics. *Economic Geology*, **58** (8), 1246-1266.

The doubt on the doubt itself, in :eq:`eq-quarry-scale`:

.. paper:: Kitanidis (1986)
   :doi: 10.1029/WR022i004p00499

   Kitanidis, P. K. (1986). Parameter uncertainty in estimation of spatial functions: Bayesian analysis. *Water Resources Research*, **22** (4), 499-507.

.. paper:: Handcock and Stein (1993)
   :doi: 10.1080/00401706.1993.10485354

   Handcock, M. S., Stein, M. L. (1993). A Bayesian analysis of kriging. *Technometrics*, **35** (4), 403-410.

The boreholes that met no good rock:

.. paper:: Robert (1995)
   :doi: 10.1007/BF00143942

   Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing*, **5** (2), 121-125.

The value of a new borehole:

.. paper:: Eidsvik and Ellefmo (2013)
   :doi: 10.1007/s11004-013-9457-2

   Eidsvik, J., Ellefmo, S. L. (2013). The value of information in mineral exploration within a multi-Gaussian framework. *Mathematical Geosciences*, **45** (7), 777-798.

How to judge a range:

.. paper:: Gneiting et al. (2007)
   :doi: 10.1111/j.1467-9868.2007.00587.x

   Gneiting, T., Balabdaoui, F., Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B*, **69** (2), 243-268.

.. code-dropdown:: /../scripts/learn_rock_top.py
   :language: python
   :title: View the script that learns the rule and tests it

.. code-dropdown:: /../scripts/generate_theory_estimates.py
   :language: python
   :title: View the script of the figure on this page
