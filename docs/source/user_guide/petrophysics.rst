.. _guide-petrophysics:

From resistivity to rock properties
===================================

A section gives ohm.m, and a hydrogeologist asks for porosity, clay or
permeability. Rock samples make the link between them: measure both on the same
samples, fit a law, then apply it to the section, as in
:ref:`guide-petrophysics-section`. :mod:`watex.petrophysics` holds
the usual laws.

Porosity of a clean rock
------------------------

In a rock without clay, the current follows the water in the pores. Archie's law
(:eq:`eq-archie`) says how the resistivity falls when the :term:`porosity` grows.
Six samples were filled with water of 20 ohm.m:

.. code-block:: pycon

   >>> from watex.petrophysics import ArchieModel
   >>> porosity = [0.08, 0.12, 0.16, 0.20, 0.25, 0.30]
   >>> resistivity = [2446, 1100, 640, 384, 299, 206]
   >>> model = ArchieModel().fit(porosity, resistivity, 20)
   >>> print(model.summary())
   Archie's law
     tortuosity           1
     cementation          1.897
     saturation_exponent  2
     misfit               1.1
   >>> model.intervals_.round(2)
                value   low  high
   cementation    1.9  1.87  1.92

``cementation`` is the exponent of the law. It is near 1.3 in loose sand and
near 2 in a cemented rock. The law now turns a resistivity of the section into a
porosity, if the resistivity of the water is known:

.. code-block:: pycon

   >>> model.porosity([300, 1000], water_resistivity=20).round(2)
   array([0.24, 0.13])

For a rock with clay, these porosities would be too high, because the clay also
carries current. :class:`~watex.petrophysics.WaxmanSmitsModel` takes it into
account. It needs the :term:`cation exchange capacity <CEC>` of the samples.

How much current goes along the grains
--------------------------------------

When you have one sample instead of many, change the water. The part of the
current that goes along the grains stays the same when the water becomes more
salty:

.. code-block:: pycon

   >>> from watex.petrophysics import SurfaceConductivityModel
   >>> water = [0.5, 2, 10, 50]
   >>> rock = [5.9, 23, 95, 260]
   >>> print(SurfaceConductivityModel().fit(rock, water).summary())
   Surface conductivity
     formation_factor      12.02
     surface_conductivity  0.002183 S/m
     misfit                0.09089

With the water of 50 ohm.m, the ratio of the two resistivities is only 5.2, while
the true :term:`formation factor` is 12. Most of the current went along the
grains. Archie's law on this one measurement would give a wrong porosity.

The spectrum of a sample
------------------------

:class:`~watex.petrophysics.ColeCole` fits one relaxation to a complex
resistivity, measured in the laboratory or taken from a
:ref:`SIP section <guide-sip>`. The spectrum here is calculated, so the answer is
known: 80 ohm.m, a chargeability of 0.15 and a time of 0.5 s.

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.petrophysics import ColeCole
   >>> frequency = np.logspace(-2, 3, 16)
   >>> relaxation = 1 / (1 + (2j * np.pi * frequency * 0.5) ** 0.45)
   >>> spectrum = 80 * (1 - 0.15 * (1 - relaxation))
   >>> model = ColeCole().fit(frequency, spectrum)
   >>> model.intervals_.round(2)
                       value    low   high
   resistivity         80.00  79.47  80.53
   chargeability        0.15   0.14   0.16
   relaxation_time      0.50   0.44   0.57
   frequency_exponent   0.45   0.43   0.47

.. figure:: /images/user_guide/petrophysics_archie_cole_cole.png
   :alt: Samples along the line of equal values, and a phase curve with its model.
   :align: center
   :width: 95%

   Archie's law on the six samples, and the phase of the spectrum with its
   Cole-Cole model.

Other models take the same data. :class:`~watex.petrophysics.MaximumPhaseAngle`
describes the same curve by the height of its peak, which the data give more
surely than the chargeability. :class:`~watex.petrophysics.DoubleColeCole` has two
peaks, :class:`~watex.petrophysics.HavriliakNegami` a peak that is not
symmetrical, and :class:`~watex.petrophysics.DebyeDecomposition` supposes no shape:

.. code-block:: pycon

   >>> from watex.petrophysics import DebyeDecomposition, MaximumPhaseAngle
   >>> peak = MaximumPhaseAngle().fit(frequency, spectrum)
   >>> round(peak.maximum_phase_, 1), round(peak.peak_time_, 2)
   (30.0, 0.42)
   >>> debye = DebyeDecomposition().fit(frequency, spectrum)
   >>> round(debye.total_chargeability_, 2)
   0.13

The last value is lower than 0.15, because the decomposition counts only the
relaxations that fall in the measured frequencies.

A decay curve, measured after the current stops, goes to
:class:`~watex.petrophysics.StretchedExponential`:

.. code-block:: pycon

   >>> from watex.petrophysics import StretchedExponential
   >>> time = np.linspace(0.05, 2, 20)
   >>> decay = 30 * np.exp(-((time / 0.5) ** 0.6))
   >>> curve = StretchedExponential().fit(time, decay)
   >>> round(curve.chargeability_, 1), round(curve.relaxation_time_, 2)
   (30.0, 0.5)

Permeability
------------

:class:`~watex.petrophysics.SIPPermeabilityRegressor` learns a power law between
the permeability of samples and their electrical properties, such as the
formation factor and the imaginary conductivity:

.. code-block:: pycon

   >>> from watex.petrophysics import SIPPermeabilityRegressor
   >>> rng = np.random.default_rng(0)
   >>> factor = rng.uniform(4, 25, 30)
   >>> imaginary = 10 ** rng.uniform(-5.5, -4, 30)
   >>> k = 2e-22 / factor / imaginary**2 * 10 ** rng.normal(0, 0.2, 30)
   >>> law = SIPPermeabilityRegressor()
   >>> law = law.fit(np.c_[factor, imaginary], k)
   >>> law.exponents_.round(1), round(float(law.spread_), 2)
   (array([-1. , -1.9]), 0.23)

The exponents are those of the example, -1 and -2. A ``spread_`` of 0.2 is in
powers of ten: the permeability is known within a factor of 1.6.

.. warning::

   No exponent of the literature is built in, because they change with the rock.
   A law that was fitted on sandstone says nothing about a weathered granite.
   Use samples of your area, and stay within the range that they cover.

Go further
----------

.. toctree::
   :maxdepth: 1

   petrophysics_section

.. code-dropdown:: /../scripts/generate_user_guide_petrophysics.py
   :language: python
   :title: View the script of the figure on this page
