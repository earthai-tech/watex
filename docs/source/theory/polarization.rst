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

.. _theory-coupling:

What comes from the cables
--------------------------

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
usual for the narrow band of a field survey, and it is also why ``SSIP`` gives a
phase and not a relaxation time.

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
