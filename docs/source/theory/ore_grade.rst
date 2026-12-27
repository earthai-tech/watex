.. _theory-ore-grade:

Grade and tonnage of an ore
===========================

A quarry sells the rock itself. A mine sells the metal in it, and no electrical measurement gives a grade. The lines show where the ground is polarized, everywhere but without grade. The boreholes give the grade, but only along a
few lines. :class:`~watex.OreEstimate` joins both. This page gives its equations, from the assays to the range of the tonnes.

What is calculated
------------------

Let :math:`g_j` be the grade of the cell :math:`j`, :math:`v` the volume of a cell (m³), :math:`d` the density (t/m³) and :math:`g_c` the cut-off grade, the lowest one that is ore. The tonnes, the mean grade and the metal
of the ore are

.. math::
   :label: eq-ore-tonnes

   T = d \, v \sum_j I_j, \qquad
   \bar{g} = \frac{\sum_j I_j \, g_j}{\sum_j I_j}, \qquad
   M = T \, \bar{g}, \qquad
   I_j = \begin{cases} 1 & g_j \ge g_c \\ 0 & g_j < g_c \end{cases}

with the grade as a fraction: 0.01 for 1 %, and :math:`10^{-6}` for 1 g/t. All the difficulty is in :math:`g_j`, because almost no cell is drilled.

Samples of equal length
-----------------------

A sample of 0.5 m must not count as much as one of 3 m. The samples are first joined into pieces of the same length, the height of a cell by default. With samples of grade :math:`g_k` that have the length :math:`l_k` inside the piece,

.. math::
   :label: eq-ore-composite

   g = \frac{\sum_k l_k \, g_k}{\sum_k l_k}

A piece that is sampled on less than half of its length is left out.

What the lines say
------------------

For scattered grains, the chargeability grows in a straight line with the volume of sulfide (Revil and others, 2022): see :eq:`eq-sulfide-volume`. So only what is over the chargeability of the barren ground can follow a grade. WATex
takes two readings in each cell:

.. math::
   :label: eq-ore-readings

   m_1 = \ln \left( 1 + \frac{\max(M_a - M_{40}, \, 0)}{(M_{99} - M_{40}) / 8} \right), \qquad
   m_2 = \frac{\ln \rho - \overline{\ln \rho}}{s_{\ln \rho}}

where :math:`M_a` is the chargeability or the phase, and :math:`M_{40}` and :math:`M_{99}` the values that 40 and 99 percent of the cells do not reach. The first one stands for the barren ground. :math:`\rho` is the resistivity, with the
mean and the deviation of its logarithm.

Model of the grade
------------------

Grades are never negative, and a few are very high, so the model is written for their logarithm:

.. math::
   :label: eq-ore-model

   y = \ln (g + g_0) = a + b_1 m_1 + b_2 m_2 + e

The small :math:`g_0`, 5 percent of the cut-off, lets a grade of zero have a logarithm. The first terms are a trend that the lines give everywhere. The rest :math:`e` is what they can not explain. It is linked in space:

.. math::
   :label: eq-ore-covariance

   \operatorname{cov}(e_i, e_j) = \sigma^2 R_{ij}, \qquad
   R_{ij} = (1 - n) \, e^{-h_{ij} / r} + n \, \delta_{ij}

with the distance :math:`h_{ij}`, the distance of correlation :math:`r`, and the nugget :math:`n`, the part that changes from one sample to the next (:math:`\delta_{ij}` is 1 for a sample with itself, and 0 otherwise). This is
:term:`kriging` with an external drift (Hudson and Wackernagel, 1994).

Near a borehole, the grade follows its assays. Far from it, the grade goes back to the trend. The slope :math:`b_1` is ``link_``: at 1, twice the polarization over the barren ground is about twice the grade, and at 0, the lines
say nothing about it.

What a few boreholes can teach
------------------------------

Four or five boreholes can not give :math:`a`, :math:`b_1`, :math:`b_2`, :math:`\sigma`, :math:`r` and :math:`n` alone. WATex starts from what is usual, and lets the boreholes change it. This is Bayesian kriging (Kitanidis, 1986;
Handcock and Stein, 1993). Before the boreholes, the coefficients :math:`\boldsymbol{\beta} = (a, b_1, b_2)` are expected near

.. math::
   :label: eq-ore-prior

   \boldsymbol{\beta}_0 = (\ln 2 g_0, \; 1, \; 0), \qquad
   \boldsymbol{\beta} \sim \mathcal{N} \left( \boldsymbol{\beta}_0, \; \sigma^2 \boldsymbol{\Lambda}^{-1} \right)

so a ground without polarization is poor, the grade is in proportion to the excess of chargeability, and the resistivity says nothing. At the copper mine of Abassabad, in Iran, Mostafaei and Ramazi (2019) compared both with boreholes: the
chargeability followed the copper, and the resistivity did not help. :math:`\boldsymbol{\Lambda}` is diagonal, and leaves a doubt of about 0.5 on each one. With
the :math:`N` pieces of borehole :math:`\mathbf{y}` and their readings :math:`\mathbf{X}`, the best coefficients and the variance become

.. math::
   :label: eq-ore-posterior

   \mathbf{A} = \kappa \, \mathbf{X}^{\mathsf{T}} \mathbf{R}^{-1} \mathbf{X} + \boldsymbol{\Lambda}, \qquad
   \hat{\boldsymbol{\beta}} = \mathbf{A}^{-1} \left( \kappa \, \mathbf{X}^{\mathsf{T}} \mathbf{R}^{-1} \mathbf{y} + \boldsymbol{\Lambda} \boldsymbol{\beta}_0 \right)

.. math::
   :label: eq-ore-variance

   \nu = 4 + \tau N, \qquad
   s^2 = \frac{1}{\nu} \left[ 4 + \tau \, \hat{\mathbf{e}}^{\mathsf{T}} \mathbf{R}^{-1} \hat{\mathbf{e}}
   + (\hat{\boldsymbol{\beta}} - \boldsymbol{\beta}_0)^{\mathsf{T}} \boldsymbol{\Lambda} (\hat{\boldsymbol{\beta}} - \boldsymbol{\beta}_0) \right]

where :math:`\hat{\mathbf{e}} = \mathbf{y} - \mathbf{X} \hat{\boldsymbol{\beta}}`, and :math:`\mathbf{y}` is centered and divided by its deviation, or by 0.8 if the deviation is smaller. :math:`\boldsymbol{\beta}_0` changes in the same way.

The numbers :math:`\kappa = 0.3` and :math:`\tau = 0.05` are not in the usual equations, where both are 1. Two hundred pieces from five boreholes are not two hundred independent facts, and a model that believes it becomes sure of a wrong
answer. Giving less weight to the data of a model that is not exact is a known and valid way to update a belief (Bissiri and others, 2016). Both numbers, the weight 4 and the limit 0.8 were adjusted on simulated deposits.

Fifteen models together
-----------------------

The distance :math:`r` and the nugget :math:`n` change the tonnage, and few boreholes can choose them. WATex tries five distances, from 0.04 to 0.6 of the size of the drilled ground, with three nuggets: 0.05, 0.2 and 0.45. Each of the 15 models
receives a weight that says how well it explains the boreholes:

.. math::
   :label: eq-ore-weights

   \ln w = - \frac{\tau}{2} \ln |\mathbf{R}| - \frac{1}{2} \ln |\mathbf{A}| - \frac{\nu}{2} \ln s^2 + \text{constant}

All of them stay, with their weight. Keeping only the best one would hide the doubt on the choice, and give a range that is too narrow (Hoeting and others, 1999).

Possible deposits
-----------------

WATex draws 200 deposits that agree with the boreholes: this is conditional simulation (Journel, 1974). Each one takes a model from the 15, with its weight, then a variance and coefficients:

.. math::
   :label: eq-ore-draw

   \sigma^2 = c^2 \, \frac{\nu \, s^2}{\chi^2_\nu}, \qquad
   \boldsymbol{\beta} \sim \mathcal{N} \left( \hat{\boldsymbol{\beta}}, \; \sigma^2 \mathbf{A}^{-1} \right)

and a random field :math:`f` with the correlation :math:`(1 - n) \, e^{-h / r}`, made of 600 waves (Shinozuka and Deodatis, 1991, describe this way of drawing). The field knows nothing of the boreholes, so kriging corrects it:

.. math::
   :label: eq-ore-condition

   y_j = \mathbf{x}_j^{\mathsf{T}} \boldsymbol{\beta} + \sigma f_j
   + \mathbf{k}_j^{\mathsf{T}} \mathbf{R}^{-1} \left( \mathbf{y} - \mathbf{X} \boldsymbol{\beta} - \sigma \mathbf{f}_h - \sigma \sqrt{n} \, \boldsymbol{\eta} \right)

with the correlation :math:`\mathbf{k}_j` of the cell with the samples, the field :math:`\mathbf{f}_h` at the samples, and a random noise :math:`\boldsymbol{\eta}`. The nugget is in the samples and not in the cell, because the small changes cancel in the volume of a
cell. The factor :math:`c` is 1 up to 8 boreholes, then grows by 0.025 for each one, up to 1.3: with many boreholes, the ranges were a little too narrow on simulated deposits.

The grade of the cell is :math:`g_j = e^{y_j} - g_0`, never under 0 nor over ``top_cut``. By default, this limit is 1.5 times the best piece of borehole, or 5 times the cut-off if this is more. Without it, a few cells of a logarithmic model could hold most of the metal.

Why not count the ore on the mean map
-------------------------------------

The mean of the deposits is the best guess for one cell. It is a bad map to count the ore, because it is too smooth: it has fewer rich cells than the ground, and more middle ones.

.. figure:: /images/theory/deposits_of_an_ore.png
   :alt: Sections of two possible deposits and of their smooth mean, and the tonnes of ore against the cut-off, too low on the mean for the rich ore.
   :align: center
   :width: 100%

   The simulated ore of :ref:`guide-ore`, with five boreholes. Left: two deposits that agree with the boreholes, and the mean of all. Right: tonnes against the cut-off grade.

Over 0.9 % of copper, the true ore has 0.43 Mt. The mean map gives 0.16 Mt, and the middle of the deposits 0.38 Mt. So each deposit is counted with :eq:`eq-ore-tonnes`, and the ranges come from the 200 results: P95, P50 and P5
are the numbers that 95, 50 and 5 percent of them reach. The density is drawn too, between your two values, or around the mean of the assays.

The figure also shows a limit. Under a cut-off of 0.2 %, the truth is below the range: this ore has a sharp edge, and the model puts a halo of poor ore around it. Do not read the curve far under the grades that interest you.

Test with the boreholes themselves
----------------------------------

:meth:`~watex.OreEstimate.hide_boreholes` takes out one borehole with all its pieces, learns again from the others, and compares its mean grade with the range that they give. A whole borehole is hidden and not a few pieces, because
the next piece of the same borehole would give the answer. If several boreholes are out of their range, the range of the tonnes can not be trusted either.

On 100 simulated deposits that did not serve to adjust the method, 60 usual and 40 with graphite or clay, the range of 90 percent held the true tonnes in 92 to 97 percent of the usual sites when the boreholes were in the strongest polarization. With graphite or clay, it was 80 to 95 percent, so a little too narrow
with many boreholes. On a blind grid of 20 boreholes, it was only 23 percent. The table is in :ref:`guide-ore`. No real deposit has been compared yet.

Place of the next boreholes
---------------------------

For a quarry, the best borehole is the one that reduces the doubt most. For an ore, it must also meet the ore. A path :math:`p` in the ground is worth the metal that it can meet and that no borehole has reached:

.. math::
   :label: eq-ore-next

   U(p) = \sum_{j \in p} \mathbb{E} \left[ I_j \, g_j \right] \left( 1 - e^{- (D_j / 2 l)^2} \right)

with the distance :math:`D_j` to the nearest sample, and the side :math:`l` of a cell. The mean :math:`\mathbb{E}` is over the 200 deposits. A long body is only crossed at a right angle, since a borehole along it would show a thickness that does not exist.
After each choice, the distances are counted again with the new borehole.

What the range holds
--------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - In the range
     - Not in the range
   * - The grade between the boreholes
     - Ore under the lines, or outside of them
   * - How the grade follows the lines, here
     - A link that changes inside the site, such as two kinds of ore. ``hide_boreholes`` can show it
   * - The distance of correlation, the nugget and the variance
     - A fault or a fold that cuts the ore
   * - The density
     - Assays that are wrong in one direction, or poor core that was not sampled
   * - The choice between 15 models
     - ``top_cut``, which is one fixed value
   * - The coefficients of the trend
     - Losses and dilution of the mine, recovery of the plant, price

.. _theory-ore-reserve:

From this range to a reserve
----------------------------

Three words have a legal meaning, in the template that the national codes share (CRIRSCO, 2024):

- an **exploration target** is a potential, given as a range of tonnes and a range of grade, because the exploration is not sufficient for more. This is the closest word to the result of WATex;
- a **mineral resource** has reasonable prospects for economic extraction. It needs enough good boreholes, checked assays, and a competent person who signs;
- a **mineral reserve** is the part of a measured or indicated resource that can be mined with profit, after the modifying factors: mining, plant, price, environment, law and people.

So no equation turns the numbers of this page into a reserve. Dominy and others (2002) list the errors on the way: samples, assays, geology, estimate, then the technical and economic numbers. They also note
that a reserve is usually given as one number, without its doubt. The range of this page is a way to show it from the first boreholes.

One economic number can be tried early, the cut-off. A tonne pays for itself when its metal is worth its cost:

.. math::
   :label: eq-cut-off

   g_c = \frac{C}{R \, P}

with the cost :math:`C` of the treatment and of the offices for one tonne of ore, the part :math:`R` of the metal that the plant recovers, and the price :math:`P` for one tonne of metal; :math:`g_c` is then a fraction. A real study chooses a cut-off that changes with the years
and with the capacity of the mine (Asad and others, 2016). Because :math:`P` changes too, look at :meth:`~watex.OreEstimate.curve` and not at one value.

References
----------

Chargeability and the volume of sulfide:

.. paper:: Revil et al. (2022)
   :doi: 10.3390/min12050571

   Revil, A., Vaudelet, P., Su, Z., Chen, R. (2022). Induced polarization as a tool to assess mineral deposits: a review. *Minerals*, **12** (5), 571.

IP, resistivity and boreholes together, on a real copper ore:

.. paper:: Mostafaei and Ramazi (2019)
   :doi: 10.19111/bulletinofmre.502794

   Mostafaei, K., Ramazi, H. (2019). Mineral resource estimation using a combination of drilling and IP-Rs data using statistical and cokriging methods. *Bulletin of the Mineral Research and Exploration*, **160**, 177-195.

Kriging with an external drift:

.. paper:: Hudson and Wackernagel (1994)
   :doi: 10.1002/joc.3370140107

   Hudson, G., Wackernagel, H. (1994). Mapping temperature using kriging with external drift: theory and an example from Scotland. *International Journal of Climatology*, **14** (1), 77-91.

Kriging when the trend and the variance are not known:

.. paper:: Kitanidis (1986)
   :doi: 10.1029/WR022i004p00499

   Kitanidis, P. K. (1986). Parameter uncertainty in estimation of spatial functions: Bayesian analysis. *Water Resources Research*, **22** (4), 499-507.

.. paper:: Handcock and Stein (1993)
   :doi: 10.1080/00401706.1993.10485354

   Handcock, M. S., Stein, M. L. (1993). A Bayesian analysis of kriging. *Technometrics*, **35** (4), 403-410.

Less weight for the data, when the model is not exact:

.. paper:: Bissiri et al. (2016)
   :doi: 10.1111/rssb.12158

   Bissiri, P. G., Holmes, C. C., Walker, S. G. (2016). A general framework for updating belief distributions. *Journal of the Royal Statistical Society: Series B*, **78** (5), 1103-1130.

Several models instead of one:

.. paper:: Hoeting et al. (1999)
   :doi: 10.1214/ss/1009212519

   Hoeting, J. A., Madigan, D., Raftery, A. E., Volinsky, C. T. (1999). Bayesian model averaging: a tutorial. *Statistical Science*, **14** (4), 382-417.

Possible deposits that agree with the boreholes, and the waves that make them:

.. paper:: Journel (1974)
   :doi: 10.2113/gsecongeo.69.5.673

   Journel, A. G. (1974). Geostatistics for conditional simulation of ore bodies. *Economic Geology*, **69** (5), 673-687.

.. paper:: Shinozuka and Deodatis (1991)
   :doi: 10.1115/1.3119501

   Shinozuka, M., Deodatis, G. (1991). Simulation of stochastic processes by spectral representation. *Applied Mechanics Reviews*, **44** (4), 191-204.

Resources, reserves and cut-off:

.. paper:: Dominy et al. (2002)
   :doi: 10.2113/11.1-4.77

   Dominy, S. C., Noppé, M. A., Annels, A. E. (2002). Errors and uncertainty in mineral resource and ore reserve estimation: the importance of getting it right. *Exploration and Mining Geology*, **11** (1-4), 77-98.

.. paper:: Asad et al. (2016)
   :doi: 10.1016/j.resourpol.2016.05.005

   Asad, M. W. A., Qureshi, M. A., Jang, H. (2016). A review of cut-off grade policy models for open pit mining operations. *Resources Policy*, **49**, 142-152.

CRIRSCO (2024). `International Reporting Template for the public reporting of exploration targets, exploration results, mineral resources and mineral reserves
<https://percstandard.org/wp-content/uploads/2024/07/CRIRSCO_International_Reporting_Template_June2024_Update_Approved_for_Release_20240627.pdf>`_, clauses 5, 7 and 8.

.. code-dropdown:: /../scripts/generate_theory_estimates.py
   :language: python
   :title: View the script of the figure on this page
