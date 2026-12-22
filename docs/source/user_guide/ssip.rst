.. _guide-ssip:

Spread-spectrum induced polarization (SSIP)
===========================================

To measure many frequencies one after the other takes hours. Spread-spectrum instruments send one signal that
holds them all. :class:`~watex.SSIP` starts from the recordings of such an instrument, finds a resistance and a phase
for each measurement, removes the effect of the cables, and gives the same sections as
:ref:`SIP <guide-sip>`.

With the ``.SRS`` files of a line, all of it is one call:

.. code-block:: pycon

   >>> import watex as wx
   >>> ssip = wx.SSIP().fit("line1/*.SRS")  # doctest: +SKIP
   >>> ssip.plot(["section", "phase"])  # doctest: +SKIP

This page follows each step on a simulated line, so that you can compare the result with the truth.

One signal, many frequencies
----------------------------

The current changes its direction in an order that looks random, but that repeats itself:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.processing import pseudorandom_signal
   >>> period = pseudorandom_signal(5)
   >>> period.astype(int).tolist()[:12]
   [1, 1, 1, 1, 1, -1, -1, -1, 1, 1, -1, 1]
   >>> energy = np.abs(np.fft.rfft(period)) / len(period)
   >>> energy.round(2)[1:7]
   array([0.18, 0.18, 0.18, 0.18, 0.18, 0.18])

.. figure:: /images/user_guide/ssip_signal.png
   :alt: A pseudorandom current and its energy at each frequency.
   :align: center
   :width: 95%

   Left: two periods of the current. Right: its energy at each frequency, with that of a usual square current of
   the same length. The square current puts almost everything in its first frequency.

The energy is the same at each frequency, so one injection of a minute measures them all with the same quality. A square current gives one
good frequency and a few weak ones. The price is that the energy of each frequency is smaller, so the signal must be repeated: the
repeats also tell the error of each value.

From the recordings to the section
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 6 44 50

   * -
     - What ``fit`` does
     - Where to look at it
   * - 1
     - Reads the files, the electrodes and the topography
     - :func:`~watex.read_srs`
   * - 2
     - Divides the voltage by the current at each frequency
     - ``ssip.processor_.table_``
   * - 3
     - Takes the errors from the repeats
     - columns ``error`` and ``phase_error``
   * - 4
     - Separates the ground from the :term:`coupling` of the cables
     - ``ssip.plot_signal(a, m)``
   * - 5
     - Averages the frequencies in ``n_bands`` groups
     - ``ssip.frequency_``
   * - 6
     - Finds the sections, as SIP does
     - ``ssip.section_`` and ``ssip.plot()``

A line with a known answer
--------------------------

The ground has 200 ohm.m, and a polarized zone from 260 to 340 m, between 20 and 70 m deep. The cables add a phase that grows
with the frequency and with the square of the distance, as on a real line. The function builds the recordings: one
shot for each place of the current, each with ten repeats.

.. code-block:: pycon

   >>> from watex.survey import Shot, SpreadSpectrumSurvey
   >>> def record(plan, line, cables, random):
   ...     place = plan.to_frame()
   ...     m, n = place["m"].to_numpy(), place["n"].to_numpy()
   ...     away = (m + n) / 2 - place["a"].to_numpy()
   ...     size, hertz = np.abs(line.resistance), line.frequency
   ...     true = size * np.exp(0.001j * line.phase)
   ...     true = true + 1j * size * cables * away[:, None] ** 2 * hertz
   ...     shots = []
   ...     for a, rows in place.groupby("a").indices.items():
   ...         current = np.full((10, len(hertz)), 2 + 0j)
   ...         voltage = true[rows][:, None] * current
   ...         noise = random.normal(0, 0.002, (2, *voltage.shape))
   ...         voltage = voltage * (1 + noise[0] + 1j * noise[1])
   ...         shots.append(
   ...             Shot(f"at {a:g} m", a, np.inf, m[rows], n[rows], hertz, current, voltage)
   ...         )
   ...     return SpreadSpectrumSurvey(shots)
   >>> plan = wx.make_survey("pole_dipole", n_electrodes=32, spacing=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> m = mesh.fill(0.03)
   >>> m[mesh.box(x=(260, 340), depth=(20, 70))] = 0.25
   >>> ground = wx.SpectralGround2D(mesh, 200, m, 1.0, 0.2)
   >>> hertz = 0.0625 * np.arange(1, 17)
   >>> line = ground.simulate(plan, hertz, noise=0, phase_noise=0)
   >>> survey = record(plan, line, -4e-7, np.random.default_rng(0))
   >>> ssip = wx.SSIP().fit(survey)
   >>> summary = ssip.summary()
   >>> {name: round(float(summary[name]), 2) for name in ("misfit", "phase_misfit", "known", "coupling")}
   {'misfit': 1.62, 'phase_misfit': 1.19, 'known': 0.0, 'coupling': 4.76}

.. figure:: /images/user_guide/ssip_sections.png
   :alt: The resistivity, the phase and the normalized polarization of the line.
   :align: center
   :width: 95%

   Resistivity, phase and quadrature conductivity. The box is the true zone. The resistivity does not see it.

The resistivity is uniform, as it should be, and the zone exists only in the polarization. An ERT of the same line would have found
nothing. The place along the line is right. The top is not: the color goes up to the surface, although the zone starts at 20 m, because the
electrodes are 20 m apart and the section is smooth.

The table before the inversion
------------------------------

Look at the values before the sections. ``processor_`` keeps one row for each measurement:

.. code-block:: pycon

   >>> import pandas as pd
   >>> table = ssip.processor_.table_
   >>> away = (table[["m", "n"]].mean(axis=1) - table["a"]).abs()
   >>> group = pd.cut(away, [0, 100, 200, 400])
   >>> columns = ["resistance", "phase", "phase_error", "coupling"]
   >>> table.groupby(group, observed=True)[columns].median().round(2)
               resistance  phase  phase_error  coupling
   (0, 100]          0.26  -2.60         0.47     -1.80
   (100, 200]        0.05  -3.68         0.55     -7.61
   (200, 400]        0.03  -2.46         0.68    -27.21

The resistance falls by ten between the short and the long distances, and the error of the phase grows. The coupling, in mrad for each hertz,
grows much faster: beyond 200 m, one hertz of it is ten times the phase of the ground. A long line without this correction measures
its cables.

One measurement, near and far
-----------------------------

``plot_signal`` draws one row of the table at every frequency. Always look at a short and at a long one:

.. code-block:: pycon

   >>> ax = ssip.plot_signal(a=0, m=60)
   >>> ax = ssip.plot_signal(a=0, m=300)

.. figure:: /images/user_guide/ssip_near_and_far.png
   :alt: The phase of a short and of a long measurement, with and without the cables.
   :align: center
   :width: 95%

   A short measurement (left) and a long one (right). The points are the recordings, and the lines are the two parts that
   WATex separates.

On the left, the two lines stay inside the error bars: most of the phase is the ground. On the right it goes down in a straight line with the frequency: this is the
cables. When the long measurements of your line look like the left figure, the cables were well laid. Look at the scales: 6 mrad on the left, 50 on the right.

How many groups of frequencies?
-------------------------------

.. code-block:: pycon

   >>> for bands in (2, 8):
   ...     test = wx.SSIP(n_bands=bands).fit(survey)
   ...     part = test.section_
   ...     zone = part["x"].between(270, 330) & part["depth"].between(25, 60)
   ...     phase = part["phase"][zone].median()
   ...     print(f"{bands} groups: {phase:.1f} mrad in the zone, known {test.known_:.0%}")
   2 groups: -9.0 mrad in the zone, known 0%
   8 groups: -8.3 mrad in the zone, known 0%

The phase of the zone hardly changes, so the default of 4 is enough. More groups do not give a relaxation time: the band of these
instruments, from 0.06 to 1 Hz here, is about one decade, and ``known`` stays at 0. Use the phase, and leave the numbers of Cole and
Cole to a :ref:`SIP survey <guide-sip-frequencies>` with a wider band.

Another instrument
------------------

If your instrument writes the current and the voltage against time, :func:`watex.processing.shot_from_signals` makes the spectra. Give
the sampling rate, the first frequency of the signal, and the places of the electrodes:

.. code-block:: pycon

   >>> from watex.processing import shot_from_signals
   >>> period = pseudorandom_signal(5, samples_per_step=8)
   >>> current = 2 * np.tile(period, 10)
   >>> noise = np.random.default_rng(1).normal(0, 0.05, current.size)
   >>> shot = shot_from_signals(
   ...     current,
   ...     0.2 * current + noise,
   ...     sampling_rate=len(period) * 0.0625,
   ...     base_frequency=0.0625,
   ...     m=[40],
   ...     n=[60],
   ...     a=0,
   ... )
   >>> shot
   Shot('shot', a=0, 1 channels, 10 repeats, 16 frequencies)

Put the shots of the line in a ``SpreadSpectrumSurvey``, as above, and give it to ``fit``.

All the options
---------------

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Option
     - Default
     - When to change it
   * - ``remove_coupling``
     - ``True``
     - ``False`` only to see what the cables do
   * - ``n_bands``
     - 4
     - 2 on a noisy line
   * - ``phase_error``
     - 1 mrad
     - 3 or more when neighbors disagree; it is added to the error of the repeats
   * - ``style``, ``error``, ``robust``, ``flatness``, ``depth``, ``max_iter``
     - as in ERT
     - See :ref:`the options of ERT <guide-ert-settings>`

``fit`` also takes ``b``, the position of the far electrode, and ``topography``. If the far electrode is less than ten times the length
of the line away, give its position.

.. warning::

   The coupling between the cables grows with the frequency and with the length
   of the line. For long lines it can be larger than the signal of the ground,
   and no correction is perfect. Measure some points twice, and trust the short
   distances first.

A script for your own line
--------------------------

This script reads the ``.SRS`` files of a folder, fits the line with and without the correction, draws the views, and writes the table of the
measurements: ``python study_ssip.py line1 --topography hills.csv``.

.. code-dropdown:: /../scripts/study_ssip.py
   :language: python
   :title: View the script: study_ssip.py

Go further
----------

.. toctree::
   :maxdepth: 1

   ssip_cables

.. code-dropdown:: /../scripts/generate_user_guide_ssip.py
   :language: python
   :title: View the script of the figures on this page
