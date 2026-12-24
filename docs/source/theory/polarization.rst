.. _theory-polarization:

Polarization of the ground
==========================

When a current crosses a wet rock, ions gather along the grains and at the narrow
parts of the pores. When the current stops, they go back, and a small voltage
decays during a second or so. The rock behaved like a weak battery. The effect
depends on the surface of the grains, so it speaks of clay and of the size of the
pores, which the resistivity mixes with the water.

Three ways to measure it
------------------------

In the time domain, the :term:`chargeability` compares the voltage after the current
stops with the voltage before, in mV/V. In the frequency domain, the voltage comes a
little late after an alternating current. The delay is a :term:`phase`, in
milliradians. The resistivity is then a complex number:

.. math::
   :label: eq-complex-resistivity

   \rho^*(\omega) = |\rho| \, e^{i \varphi},
   \qquad \omega = 2 \pi f

A polarized ground has a negative phase :math:`\varphi`. WATex keeps this sign in the
data and in the results, and draws minus the phase so that a strong polarization
looks strong. Files of Res2dinv have the opposite sign, and ``read_ert`` changes it.

Neither number belongs to the grains alone. If the water becomes more salty, the
current through the pores grows, the current of the polarization does not, and the
phase falls. The imaginary part of the conductivity does not have this defect:

.. math::
   :label: eq-imaginary-conductivity

   \sigma'' = \frac{\sin(-\varphi)}{|\rho|} \approx \frac{-\varphi}{|\rho|}

For small phases it is the phase divided by the resistivity. This is the column
``normalized`` of :class:`~watex.IP` and :class:`~watex.SIP`, in mS/m. The
:term:`normalized chargeability`, in the time domain, is the chargeability divided
by the resistivity, with the same meaning.

.. _theory-decay:

Decay and its windows
---------------------

After the current stops, the instrument reads the voltage in windows of time, one after the other. The chargeability of the file is the mean
of these windows, divided by the voltage :math:`V_0` during the current:

.. math::
   :label: eq-decay-window

   M = \frac{1}{V_0 \, (t_2 - t_1)} \int_{t_1}^{t_2} V(t) \, dt

.. figure:: /images/theory/decay_and_kinds.png
   :alt: A decay with its windows, and the plane of the resistivity and the chargeability cut in four kinds.
   :align: center
   :width: 95%

   Left: a decay in eight windows. The coupling of the cables is only in the first ones. Right: the four kinds of ground. The dotted
   lines have the same metal factor.

So :math:`M` is no property of the ground alone: later windows give a smaller number on the same rock. Compare only lines with the same windows.

The curve also shows what the mean hides. The voltage of a ground falls smoothly with the logarithm of the time. WATex fits each curve with a
parabola on this axis, plus a steep start for the coupling. A curve that is usually more than 10 percent away from this fit is noise or a poor
contact, and the step ``decay_shape`` rejects it. The coupling dies in some tens of milliseconds, so ``decay_window`` takes it out with a later
start (:ref:`guide-processing-decays`).

.. _theory-cole-cole:

A spectrum and its time
-----------------------

The ions need more time to cross a large pore than a small one. A slow current
gives them time, a fast one does not, and the phase has a peak between the two. The
model of Cole and Cole, in the form of Pelton et al. (1978), describes it with four
numbers:

.. math::
   :label: eq-cole-cole

   \rho^*(\omega) = \rho_0 \left[ 1 - m \left( 1 -
   \frac{1}{1 + (i \omega \tau)^c} \right) \right]

:math:`\rho_0` is the resistivity at very low frequency, :math:`m` the chargeability,
from 0 to 1, :math:`\tau` the :term:`relaxation time` in seconds, and :math:`c` the
frequency exponent, from 0 to 1. A small :math:`c` makes a wide peak, which means
many sizes of pores.

.. figure:: /images/theory/cole_cole_phase.png
   :alt: Phase curves for three relaxation times, and for three exponents.
   :align: center
   :width: 95%

   The relaxation time moves the peak (left). The exponent changes its width
   (right). The grey band is a survey from 0.1 to 1 Hz.

The grey band shows the main difficulty. Inside it, the three curves on the left are
only slopes, and several models fit any of them. This is why :class:`~watex.SIP`
marks a relaxation time as ``known`` only if all the models that fit agree within a
factor of 10. Outside this case use the phase, which is always measured.

.. _theory-short-long:

A narrow band can still say on which side of it the peak is. The time whose peak is in the middle of the band, from :math:`f_1` to
:math:`f_2`, is about:

.. math::
   :label: eq-middle-time

   \tau_0 = \frac{1}{2 \pi \sqrt{f_1 f_2}}

If the phase grows toward the low frequencies, all the times that fit can be longer than :math:`\tau_0`, even when none of them is known. The
column ``relaxation`` then says ``"long"``, or ``"short"`` in the opposite case. With 0.16 to 0.9 Hz, a study of 600 simulated spectra gave the time
in 6 percent of the cases and its side in 46 percent, and the side was right each time (:ref:`guide-sip-short-long`).

.. _theory-ore:

Metal grains and ore
--------------------

A grain of sulfide conducts with electrons, and the water around it with ions. The charges stop at its surface, so a small volume of grains
makes a strong polarization, much stronger than that of clay. For scattered grains that do not touch each other, the chargeability grows with their volume
:math:`\phi_m` and not much with the mineral (Revil and others, 2022):

.. math::
   :label: eq-sulfide-volume

   M \approx \frac{9}{2} \, \phi_m + M_b

:math:`M_b` is the chargeability of the rock without grains, and :math:`M` is a fraction: 0.05 for 50 mV/V. A rock with 50 mV/V in a background of 5
has about 1 percent of grains in volume. The column ``sulfide_percent`` of :meth:`~watex.IP.ore_indicators` gives this number. It has three limits:

- the inversion spreads a small body, so its :math:`M`, and then the volume of grains, comes out too small;
- the relation is for the whole decay, from the moment when the current stops. Later windows give less;
- pyrite, graphite and magnetite count as much as a copper mineral. It is never a grade.

The size of the grains changes the time and not the strength: large grains need longer to charge. This is why the relaxation time can separate two bodies
with the same chargeability.

Two numbers sort the ground better than one. A block is polarized over twice the middle polarization of the section, and conductive under a quarter of its
middle resistivity, unless you give your own limits. This makes the four kinds of the figure above. The metal factor puts both numbers in one:

.. math::
   :label: eq-metal-factor

   MF = 1000 \, \frac{M}{\rho}

with :math:`M` in mV/V, or the phase in mrad. It is the normalized chargeability with another unit, so salt water and clay raise it too, and a resistive ore
lowers it. On a real line with copper in a resistive rock, it was the same beside the copper and elsewhere (38 and 41), while the phase separated them. Use it
beside the two others, never alone.

.. _theory-coupling:

Coupling of the cables
----------------------

The cables of the current and of the voltage act on each other like two coils. This
:term:`coupling` also gives a phase, which grows with the frequency and with the
square of the length. At a few hundred metres it can be larger than the phase of
the ground.

A check comes from physics. A real ground cannot have a phase without a change of
its amplitude: when the frequency grows, the resistivity falls (the Kramers-Kronig
relations). For a phase that changes slowly, the link is simple:

.. math::
   :label: eq-kramers-kronig

   \varphi(\omega) \approx \frac{\pi}{2} \,
   \frac{d \ln |\rho|}{d \ln \omega}

A phase of -10 mrad comes with an amplitude that loses 1.5 percent for each decade
of frequency. The coupling changes the amplitude much less. ``SIP`` reports how well
the two agree. :class:`~watex.SSIP` uses the difference to separate them. For each
measurement it fits the phase of the ground and two coupling terms, in :math:`f` and
:math:`f^{3/2}`, the first terms for a cable on a uniform ground.

This supposes that the phase of the ground changes slowly over the band. It is
usual for the narrow band of a field survey. It is also why ``SSIP`` gives a phase, and
rarely a relaxation time: a band that is narrow enough for this rule says little about the
peak.

Rocks and their water
---------------------

In a clean rock, only the water conducts. Archie (1942) found that the resistivity
of the rock is that of the water, :math:`\rho_w`, times a factor that depends on the
:term:`porosity` :math:`\phi` and on the part :math:`S_w` of the pores that is full
of water:

.. math::
   :label: eq-archie

   \rho = a \, \rho_w \, \phi^{-m} \, S_w^{-n}

:math:`a` is close to 1, :math:`m` is the cementation exponent (not the
chargeability) and :math:`n` is usually near 2. When the pores are full, the ratio
:math:`F = \rho/\rho_w` is the :term:`formation factor`.

With clay, a second current follows the surface of the grains. The two add as
conductivities:

.. math::
   :label: eq-surface-conductivity

   \frac{1}{\rho} = \frac{1}{F \rho_w} + \sigma_s

:math:`\sigma_s` does not change with the water. With fresh water it can carry most
of the current. The ratio :math:`\rho/\rho_w` is then smaller than :math:`F`, and the
porosity from Archie's law too large. This is common in weathered basement, where
the water is fresh and the clay abundant. :ref:`guide-petrophysics` shows how to
separate the two.

.. code-dropdown:: /../scripts/generate_theory_polarization.py
   :language: python
   :title: View the script of the figure on this page
