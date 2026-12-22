.. _guide-petrophysics:

Rock physics
============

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

A rock with clay
----------------

Seven samples of a clayey sandstone were measured with the same water. ``cation_exchange`` is large where there is clay:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.petrophysics import WaxmanSmitsModel
   >>> porosity = np.array([0.10, 0.13, 0.16, 0.19, 0.22, 0.26, 0.30])
   >>> clay = np.array([0.8, 0.1, 1.2, 0.4, 0.9, 0.2, 0.6])
   >>> resistivity = np.array([974, 880, 328, 330, 218, 231, 132])
   >>> simple = ArchieModel().fit(porosity, resistivity, 20)
   >>> full = WaxmanSmitsModel().fit(porosity, resistivity, 20, clay)
   >>> print(f"Archie: m = {simple.cementation_:.2f}, misfit {simple.misfit_:.1f}")
   Archie: m = 1.69, misfit 4.0
   >>> print(f"Waxman-Smits: m = {full.cementation_:.2f}, misfit {full.misfit_:.1f}")
   Waxman-Smits: m = 1.89, misfit 0.7
   >>> simple.fit_log_
   ['The model misses the data by 4.0 times their error. Another model may fit better, or the error is too small.']

A misfit near 1 means that the law explains the samples within their error. Archie's law misses them by four times, and WATex says it. What does this cost in
porosity? Take rocks that all have 15 percent, with more and more clay, and read them with a clean law:

.. code-block:: pycon

   >>> clean = ArchieModel().fit(porosity, 20 * porosity**-1.9, 20)
   >>> for amount in (0, 0.5, 1, 2):
   ...     rho = float(full.predict(0.15, 20, amount))
   ...     print(f"clay {amount}: {rho:.0f} ohm.m, read as {float(clean.porosity(rho, 20)):.0%}")
   clay 0: 722 ohm.m, read as 15%
   clay 0.5: 522 ohm.m, read as 18%
   clay 1: 409 ohm.m, read as 20%
   clay 2: 285 ohm.m, read as 25%

.. figure:: /images/user_guide/petrophysics_clay.png
   :alt: The samples against both laws, and the porosity that a clean law gives to a clayey rock.
   :align: center
   :width: 95%

   Left: measured and calculated resistivity of the seven samples with both laws. Right: the porosity that a
   clean law gives to a rock of 15 percent, when its clay grows.

The clay looks like porosity. In a weathered basement this is the usual trap: the most conductive layer is the clay, and it gives no water.
:ref:`guide-ip` helps to see it, because clay is also chargeable.

Above the water table
---------------------

When air fills a part of the pores, the current has less water to follow. :func:`~watex.petrophysics.archie` calculates the resistivity, and
``saturation`` goes back:

.. code-block:: pycon

   >>> from watex.petrophysics import archie
   >>> archie(0.2, 20, saturation=[1, 0.7, 0.4, 0.2]).round()
   array([  500.,  1020.,  3125., 12500.])
   >>> model = ArchieModel().fit([0.08, 0.12, 0.2, 0.3], [2446, 1100, 384, 206], 20)
   >>> model.saturation([500, 1000, 3000], 20, porosity=0.2).round(2)
   array([0.92, 0.65, 0.37])

A sand with a fifth of its pores filled has 25 times the resistivity of the same sand under the water. A resistive layer near the surface can be a very good aquifer
that is simply dry.

Two relaxations in one spectrum
-------------------------------

Some rocks hold two sizes of grains or pores. One Cole-Cole model then misses the spectrum, and says it with its misfit:

.. code-block:: pycon

   >>> from watex.petrophysics import DoubleColeCole, HavriliakNegami
   >>> frequency = np.logspace(-2, 3, 26)
   >>> slow = 1 - 1 / (1 + (2j * np.pi * frequency * 2) ** 0.6)
   >>> fast = 1 - 1 / (1 + (2j * np.pi * frequency * 0.002) ** 0.6)
   >>> spectrum = 80 * (1 - 0.12 * slow - 0.08 * fast)
   >>> rng = np.random.default_rng(0)
   >>> spectrum = spectrum * np.exp(1j * rng.normal(0, 0.0005, 26))
   >>> for kind in (ColeCole, HavriliakNegami, DoubleColeCole):
   ...     found = kind().fit(frequency, spectrum)
   ...     print(f"{kind.__name__}: misfit {found.misfit_:.1f}")
   ColeCole: misfit 2.7
   HavriliakNegami: misfit 2.3
   DoubleColeCole: misfit 0.2
   >>> found.intervals_.round(3)
                          value     low    high
   resistivity           80.062  79.587  80.539
   chargeability_1        0.121   0.112   0.130
   relaxation_time_1      2.004   1.794   2.240
   frequency_exponent_1   0.592   0.550   0.633
   chargeability_2        0.080   0.072   0.089
   relaxation_time_2      0.002   0.002   0.002
   frequency_exponent_2   0.589   0.536   0.640

.. figure:: /images/user_guide/petrophysics_two_peaks.png
   :alt: A phase with two peaks and three models, and the distribution of the relaxation times.
   :align: center
   :width: 95%

   Left: the phase with the three models. Right: the Debye decomposition of the same spectrum, which
   shows the two times without being told that there are two.

Begin with ``DebyeDecomposition``, which supposes nothing. If its distribution has one peak, use ``ColeCole``. If it has two, use ``DoubleColeCole``. Do not
choose the model with the most numbers because its misfit is a little lower: look at the intervals. When they are wide, the data do not
know these numbers.

Which class for which data?
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 38 34 28

   * - You have
     - Use
     - You get
   * - Porosity and resistivity of clean samples
     - ``ArchieModel``
     - Porosity or saturation of a section
   * - The same, with clay and its CEC
     - ``WaxmanSmitsModel``
     - The resistivity of a clayey rock
   * - One sample with several waters
     - ``SurfaceConductivityModel``
     - The formation factor and the part of the grains
   * - A spectrum with one peak
     - ``ColeCole``, ``MaximumPhaseAngle``
     - Strength and time of the relaxation
   * - A spectrum with a strange shape
     - ``DebyeDecomposition``, then ``DoubleColeCole``
     - The distribution of the times
   * - A decay curve
     - ``StretchedExponential``
     - Chargeability and time
   * - Samples with a measured permeability
     - ``SIPPermeabilityRegressor``
     - A law for your rock

All the options
---------------

.. list-table::
   :header-rows: 1
   :widths: 36 24 40

   * - Option
     - Default
     - When to change it
   * - ``error``
     - 0.05, or 0.03 for a decay
     - The usual error of your laboratory, as a part of the value
   * - ``ArchieModel(tortuosity=)``
     - 1
     - ``None`` to fit it, with very different porosities
   * - ``saturation_exponent``
     - fitted, or 2
     - A value that you know from another study
   * - ``phase_error``
     - 1 mrad
     - 0.1 or 0.2 for a good laboratory instrument
   * - ``amplitude_error``
     - 0.01
     - The error of the size of the resistivity
   * - ``DebyeDecomposition(smoothing=)``
     - chosen
     - Larger for a smoother distribution

A script for your own samples
-----------------------------

This script reads a table of samples and chooses between the two laws, and a spectrum if you have one:
``python study_rocks.py samples.csv --spectrum spectrum.csv``. Without files, it uses the samples of this page.

.. code-dropdown:: /../scripts/study_rocks.py
   :language: python
   :title: View the script: study_rocks.py

Go further
----------

.. toctree::
   :maxdepth: 1

   petrophysics_section

.. code-dropdown:: /../scripts/generate_user_guide_petrophysics.py
   :language: python
   :title: View the script of the figure on this page
