.. _theory-pumping:

How the water falls in a pumped borehole
========================================

The current of ERT and the water of a pumping test follow the same kind of law:
both flow from high to low, and both slow down with the distance. The difference is
that water is stored in the ground. When a pump starts, the water first comes from
near the borehole. The level then falls farther and farther away.

The Theis model
---------------

Suppose that the aquifer is confined between two tight layers, uniform and without
limits, and that the flow :math:`Q` is constant. Theis (1935) found the
:term:`drawdown` :math:`s` at the distance :math:`r` after a time :math:`t`:

.. math::
   :label: eq-theis

   s(r, t) = \frac{Q}{4 \pi T} \, W(u),
   \qquad u = \frac{r^2 S}{4 T t},
   \qquad W(u) = \int_u^\infty \frac{e^{-y}}{y} \, dy

:math:`T` is the :term:`transmissivity` (m²/s): how much water crosses one metre of
aquifer over its whole height when the level falls by one metre in a metre.
:math:`S` is the :term:`storativity`, without unit. :class:`~watex.PumpingTest` fits
both to the logarithms, so they stay positive, and gives their 95 percent intervals.

.. figure:: /images/theory/theis_and_straight_line.png
   :alt: Drawdown curves for three transmissivities, and the straight line of Cooper and Jacob.
   :align: center
   :width: 95%

   Left: three aquifers pumped in the same way, measured at 25 m. Right: the Theis
   model and the straight line, for the middle one.

A low transmissivity gives a large drawdown and a slow one, as the figure shows. The
late slope depends on :math:`T` only, and the time at which the water begins to fall
depends on both. That is why :math:`S` needs the distance :math:`r`. In the pumped
borehole itself, the losses of the screen are mixed with the drawdown, and WATex
does not give :math:`S`.

The straight line
-----------------

When :math:`u` is small, the function :math:`W` becomes a logarithm (Cooper and
Jacob, 1946):

.. math::
   :label: eq-cooper-jacob

   s \approx \frac{2.3 \, Q}{4 \pi T} \,
   \log_{10} \frac{2.25 \, T t}{r^2 S}

One line on semi-logarithmic paper then gives both numbers. WATex uses only the
times where :math:`u < 0.01`, and needs enough of them. In simulations its intervals
held the true value 87 percent of the time, against 92 to 96 for the whole curve. Use
the line to check a test, and Theis to measure it.

After the pump stops
--------------------

Stopping a pump is the same as leaving it on and adding water at the same flow. With
:math:`t` the time since the pumping began and :math:`t'` the time since it stopped,
what remains of the drawdown is:

.. math::
   :label: eq-recovery

   s' = \frac{2.3 \, Q}{4 \pi T} \, \log_{10} \frac{t}{t'}

The levels are quiet because no pump shakes them, and the losses of the screen are
gone. The recovery is often the best measurement of a test. It gives no storativity.

The losses of the borehole
--------------------------

In the pumped borehole, the drawdown has two parts (Jacob, 1947):

.. math::
   :label: eq-step-test

   s = B Q + C Q^2,
   \qquad \text{efficiency} = \frac{B Q}{B Q + C Q^2}

:math:`B Q` is what the aquifer costs. :math:`C Q^2` is the turbulence in the screen
and in the borehole, and grows with the square of the flow. A step test gives both.
An efficiency that falls over the years, at the same flow, tells that the screen is
getting blocked.

What the models leave out
-------------------------

Many aquifers of West Africa are fractured rock under a weathered layer. The water
comes first from the fractures and later from the rock, or the fracture ends and the
level falls faster. ``fit_log_`` tells when the end of the test leaves the model.
:meth:`~watex.PumpingTest.long_term_yield` then continues the last trend, which is
the more careful choice. It supposes that no rain comes for the whole duration.

A test of six hours cannot promise ten years. The longer the test, the more limits of
the aquifer it has met.

.. code-dropdown:: /../scripts/generate_theory_pumping.py
   :language: python
   :title: View the script of the figure on this page
