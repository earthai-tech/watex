.. _theory-inversion:

From measurements to a section
==============================

To calculate the voltages of a known ground is a problem with one answer. The
opposite, to find the ground that made the voltages, has many. This page explains
which one WATex chooses for ERT, IP and SIP, and what the choice means when you
read a section.

The calculation
---------------

The ground changes along the line and with the depth, but not across the line. The
current still spreads in three dimensions. A cosine transform across the line, with
a wavenumber :math:`k`, turns this into a few two-dimensional problems (Dey and
Morrison, 1979):

.. math::
   :label: eq-section-potential

   - \nabla \cdot \left( \sigma \, \nabla \tilde\phi \right)
   + k^2 \sigma \, \tilde\phi = \frac{I}{2} \, \delta(\mathbf{r} - \mathbf{r}_A)

:math:`\sigma = 1/\rho` is the conductivity (S/m), :math:`\tilde\phi` the
transformed potential and :math:`\mathbf{r}_A` the place of the electrode.
:class:`~watex.Mesh2D` cuts the section in cells that follow the hills, and linear
finite elements solve the equation on it. The apparent resistivity is the response
divided by that of a uniform ground on the same cells. Most of the error of the
cells cancels in this division, and so does the effect of the topography on the
geometric factor.

The choice of one section
-------------------------

Call :math:`\mathbf{d}` the logarithms of the measured resistivities,
:math:`\mathbf{m}` those of the blocks of the section, and :math:`f(\mathbf{m})`
the calculation above. WATex looks for the section that makes this sum small:

.. math::
   :label: eq-ert-objective

   \Phi(\mathbf{m}) =
   \left\| \mathbf{W} \left( \mathbf{d} - f(\mathbf{m}) \right) \right\|^2
   + \alpha \left\| \mathbf{C} \, \mathbf{m} \right\|^2

The first term asks the section to explain the data. :math:`\mathbf{W}` divides each
one by its error, 3 percent unless you change ``error`` or the file says more. The
second term asks neighbouring blocks to be alike: :math:`\mathbf{C}` takes their
differences, and ``flatness`` gives more weight to the vertical or to the
horizontal ones. Logarithms are used because resistivities change by factors, and
because the results stay positive.

:math:`\alpha` sets the balance. With too little smoothing, the section follows the
noise and fills with spots. With too much, the target disappears. You do not have to
choose it: WATex lowers it step by step, picks the value for which the section best
predicts measurements that were left out (generalized cross-validation), and never
fits the data better than their errors.

What the options change
-----------------------

``style="smooth"`` uses squares, as written above. They dislike one big jump more
than many small steps, so limits come out gradual. ``style="blocky"`` uses absolute
values, which accept a few big jumps. Res2dinv
offers the same choice. Neither is more true. If a structure exists in one style only, the data
do not prove it.

``robust=True`` treats in the same spirit the measurements that do not fit. A bad
contact can be wrong by a factor of ten, and its square would rule the whole
section. A measurement far from the others gets less weight, and
``n_doubtful_`` counts these. For this reason ``misfit_`` gives them less weight
too, and ``abs_error_`` counts all of them equally. Compare the second one with other
programs.

.. important::

   A small misfit does not prove that the section is right. It says that this
   section is one of those that explain the data. The smoothest one was chosen, so
   what you see is probably there, and something may still be missing: a thin layer
   or a deep fracture can hide without any effect on the misfit. Look at
   ``coverage``, and simulate your target (:ref:`guide-survey-design`).

.. _theory-ensemble:

Many sections instead of one
----------------------------

:meth:`~watex.ERT.explore` looks for the other sections that explain the data. It
solves the problem again many times, with a random error added to the data and
another to the smoothness, each of its own size (Blatter and others, 2022):

.. math::
   :label: eq-ert-ensemble

   \Phi_k(\mathbf{m}) =
   \left\| \mathbf{W} \left( \mathbf{d} - f(\mathbf{m}) \right)
   + \boldsymbol{\varepsilon}_k \right\|^2
   + \left\| \mathbf{A}_k^{1/2} \, \mathbf{C} \, \mathbf{m}
   - \boldsymbol{\eta}_k \right\|^2

:math:`\boldsymbol{\varepsilon}_k` and :math:`\boldsymbol{\eta}_k` are normal random
numbers. If :math:`f` were linear, the solutions would follow exactly the probability
of the sections given the data. It is not, so the result is an approximation.

:math:`\mathbf{A}_k` holds two amounts of smoothing, one between the columns and one
between the rows, because the ground is often in layers. They are not chosen once:
many pairs are compared by the probability that they give to the data, and each
section draws its own pair. A single amount would make the intervals too narrow.

The test on 24 simulated grounds, with 32 electrodes and 3 percent of noise, gives the
part of the blocks whose true value is in the interval of 90 percent:

.. list-table::
   :header-rows: 1

   * - Ground
     - All blocks
     - Upper half
     - Lower half
     - Zones of 20 by 5 m
   * - 1 to 3 blocks
     - 91%
     - 97%
     - 85%
     - 88%
   * - Gradual changes
     - 95%
     - 100%
     - 91%
     - 98%
   * - 3 layers
     - 90%
     - 95%
     - 84%
     - 85%

The intervals are a little too narrow at depth and for whole zones, because a sharp
limit is less likely for this method than for the geologist.

The method of Yan and others (2026) finds the sections without any smoothing, by
moving 800 of them together. It does not blur the limits, but it takes hours for one line.

Polarization in the same section
--------------------------------

The polarization is weak and does not change the paths of the current much. The
chargeability or the phase is then a linear problem on the resistivity section that
was already found (Oldenburg and Li, 1994), solved with the same smoothing. SIP adds
the frequencies as smooth changes around one reference section, so a difference
between two frequencies has to come from the data (:ref:`theory-polarization`).

.. _theory-time-lapse:

Surveys at several dates
------------------------

Call :math:`\mathbf{d}_0` and :math:`\mathbf{d}_1` the data of two dates, and
:math:`\mathbf{m}_0` the section of the first one. :class:`~watex.TimeLapse` looks for a
change :math:`\boldsymbol\delta` that explains only the difference (Lesparre and others,
2017):

.. math::
   :label: eq-time-lapse

   \mathbf{d}_1 - \mathbf{d}_0 =
   f(\mathbf{m}_0 + \boldsymbol\delta) - f(\mathbf{m}_0)

What the first section does not explain is on both sides, so it does not become a change.
:math:`\boldsymbol\delta` has the same smoothing as in :eq:`eq-ert-objective`, and accepts
sharp limits unless ``style="smooth"``.

.. _theory-hydraulic-section:

Water instead of current
------------------------

The steady flow of water around a pumped interval obeys :eq:`eq-section-potential` too:
the :term:`hydraulic conductivity` :math:`k` takes the place of :math:`\sigma`, the
:term:`drawdown` that of the voltage and the flow that of the current. So
:class:`~watex.HydraulicSection` uses the same solver, with sources in the ground. In a
uniform ground the mesh is right within 1 percent, and that error is corrected.

The conductivity of a block depends on its electrical property :math:`p`, the resistivity
or the normalized chargeability:

.. math::
   :label: eq-hydraulic-law

   \ln k = c + n \ln p + u

The tests give the constant :math:`c` and the exponent :math:`n` first. Then :math:`u`, a
smooth change with the penalty of :eq:`eq-ert-objective`, explains what is left.

Römhild and others (2024) change the electrical section in the same calculation as the
flow. We tried it with an ERT section, on 8 simulated grounds: it changed the
hydraulic conductivity by less than its error, so WATex keeps the electrical section as it
is.
