.. _guide-ssip-cables:

SSIP: remove the effect of the cables
=====================================

On a long line, the cables act on each other and add a phase that is not in the ground. This
:term:`coupling` can draw a polarized zone at depth, where people look for clay or for ore.
This page follows the data of a spread-spectrum instrument, from the signal to the section, and
shows how to see the cables and how to remove them.

One signal, many frequencies
----------------------------

The current changes its direction in an order that looks random, but that repeats itself. Its
energy is the same at many frequencies, so one injection measures them all. Take ten repeats of
such a signal, and a ground that answers with a fifth of the current:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> from watex.processing import pseudorandom_signal, shot_from_signals
   >>> period = pseudorandom_signal(5, samples_per_step=8)
   >>> current = 2 * np.tile(period, 10)
   >>> random = np.random.default_rng(0)
   >>> voltage = 0.2 * current + random.normal(0, 0.05, current.size)
   >>> shot = shot_from_signals(
   ...     current,
   ...     voltage,
   ...     sampling_rate=len(period) * 0.0625,
   ...     base_frequency=0.0625,
   ...     m=[40],
   ...     n=[60],
   ...     a=0,
   ... )
   >>> shot
   Shot('shot', a=0, 1 channels, 10 repeats, 16 frequencies)
   >>> ratio = shot.voltage[0].mean(axis=0) / shot.current.mean(axis=0)
   >>> print(np.abs(ratio).round(2)[:6])
   [0.19 0.2  0.21 0.2  0.2  0.2 ]

The ratio of voltage to current is the resistance, at 16 frequencies from 0.0625 to 1 Hz. The
repeats give its error. For an instrument that writes ``.SRS`` files, :func:`~watex.read_srs`
gives the same spectra.

A line with long cables
-----------------------

The ground has 200 ohm.m. A polarized zone lies between 260 and 340 m, from 20 to 70 m deep. The
effect of the cables is added by hand: it grows with the frequency and with the square of the
distance.

.. code-block:: pycon

   >>> from watex.survey import Shot, SpreadSpectrumSurvey
   >>> plan = wx.make_survey("pole_dipole", n_electrodes=32, spacing=20)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> m = mesh.fill(0.03)
   >>> m[mesh.box(x=(260, 340), depth=(20, 70))] = 0.25
   >>> ground = wx.SpectralGround2D(mesh, 200, m, 1.0, 0.2)
   >>> frequency = shot.frequency
   >>> line = ground.simulate(plan, frequency, noise=0, phase_noise=0)
   >>> place = plan.to_frame()
   >>> distance = (place[["m", "n"]].mean(axis=1) - place["a"]).to_numpy()
   >>> cables = -4e-7 * distance[:, None] ** 2 * frequency
   >>> size = np.abs(line.resistance)
   >>> true = size * np.exp(0.001j * line.phase) + 1j * size * cables

An instrument records one shot for each position of the current. Each one has ten repeats here,
with a small noise:

.. code-block:: pycon

   >>> shots = []
   >>> for a, rows in place.groupby("a").indices.items():
   ...     current = np.full((10, 16), 2 + 0j)
   ...     voltage = true[rows][:, None] * current
   ...     noise = random.normal(0, 0.002, (2, *voltage.shape))
   ...     voltage = voltage * (1 + noise[0] + 1j * noise[1])
   ...     m, n = place["m"].to_numpy()[rows], place["n"].to_numpy()[rows]
   ...     shots.append(
   ...         Shot(f"at {a:g} m", a, np.inf, m, n, frequency, current, voltage)
   ...     )
   >>> survey = SpreadSpectrumSurvey(shots)
   >>> survey
   SpreadSpectrumSurvey(30 shots, 414 measurements, 16 frequencies from 0.0625 to 1 Hz)

With files, all this is one line: ``survey = wx.read_srs("line1/*.SRS")``.

With and without the cables
---------------------------

:class:`~watex.SSIP` removes the coupling by default. Fit it both ways, and compare the zone with
the ground far below it:

.. code-block:: pycon

   >>> clean = wx.SSIP().fit(survey)
   >>> raw = wx.SSIP(remove_coupling=False).fit(survey)
   >>> def median(ssip, x, depth):
   ...     table = ssip.section_
   ...     part = table["x"].between(*x) & table["depth"].between(*depth)
   ...     return table[part]["phase"].median()
   >>> for name, ssip in {"removed": clean, "kept": raw}.items():
   ...     zone = median(ssip, (270, 330), (25, 60))
   ...     deep = median(ssip, (200, 400), (80, 140))
   ...     print(f"{name:8} zone {zone:.0f}, below it {deep:.0f} mrad")
   removed  zone -9, below it -5 mrad
   kept     zone -13, below it -13 mrad

With the cables, the ground below the zone looks as polarized as the zone. Without them, the
phase falls below the zone, as it should.

.. figure:: /images/user_guide/ssip_cables.png
   :alt: The phase section with the coupling, then without it, and the phase of one measurement.
   :align: center
   :width: 95%

   Top: the coupling is kept, and the section is polarized down to the bottom. Middle: it is
   removed, and the phase falls with the depth. Bottom: one long measurement. The distance between the
   two lines is the part of the cables.

The method uses a rule of physics: a ground cannot have a phase without a resistance that falls when
the frequency grows (:ref:`theory-coupling`). The cables change the phase and almost not the
resistance, and this difference tells them apart.

Check your own line
-------------------

``expected_phase`` gives the phase that the resistances announce. Compare it with the measured
phase, for short and long distances:

.. code-block:: pycon

   >>> import pandas as pd
   >>> seen = raw.spectral_survey_
   >>> table = seen.surveys[0].to_frame()
   >>> far = (table[["m", "n"]].mean(axis=1) - table["a"]).abs()
   >>> away = pd.Series(seen.phase.mean(axis=1) - seen.expected_phase())
   >>> group = pd.cut(far, [0, 100, 200, 400])
   >>> print(away.groupby(group, observed=True).median().round(1).to_string())
   (0, 100]      -1.0
   (100, 200]    -4.0
   (200, 400]   -14.7

Near the current, the two agree. The difference grows with the distance, and this is the mark of the
cables. A ground does not do this. The note of ``fit`` gives one number for the whole line, so
make this table when the line is long.

.. warning::

   The correction supposes a phase that changes slowly over the band. When a relaxation peak is
   inside it, a part of the ground can be taken for the cables. If a zone appears
   only at the longest distances, do not drill for it without another method.

   In the field, prevention is better: keep the cables of the current away from those of the
   voltage, and use short lines when the target is shallow.

.. code-dropdown:: /../scripts/generate_user_guide_ssip_cables.py
   :language: python
   :title: View the script of the figure on this page
