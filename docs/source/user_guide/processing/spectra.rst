.. _guide-processing-spectra:

Spectra and recordings
======================

Which part of a phase comes from the ground, and which part from the cables, the power lines or a bad contact? With one
frequency, nobody can say. With several, the ground helps: its phase changes slowly with the frequency. What jumps from
one frequency to the next is noise, and what grows in proportion to the frequency is the :term:`coupling` between the
cables. The steps of this page use these two facts to clean the data of :term:`SIP` and SSIP before the inversion.

.. list-table::
   :header-rows: 1
   :widths: 40 30 15 15

   * - You want to
     - Step
     - SIP
     - SSIP
   * - Keep a range of frequencies
     - ``frequencies``
     - yes
     - yes
   * - Remove one or several frequencies
     - ``spectral_remove``
     - yes
     - yes
   * - Remove the frequencies of the power lines
     - ``spectral_mains``
     - yes
     - yes
   * - Reject the spectra that are not smooth
     - ``spectral_rough``
     - yes
     -
   * - Reject the phases that do not agree with the resistance
     - ``spectral_amplitude``
     - yes
     -
   * - Correct a spike at one frequency
     - ``spectral_spikes``
     - yes
     -
   * - Remove the coupling between the cables
     - ``spectral_coupling``
     - yes
     - by the method
   * - Give the phases the right sign
     - ``spectral_sign``
     - yes
     - by the method
   * - Correct a shift or a delay of the instrument
     - ``spectral_shift``
     - yes
     - yes
   * - Smooth the spectra
     - ``spectral_smooth``
     - yes
     -
   * - Give each phase an error
     - ``spectral_errors``
     - yes
     - by the method
   * - Reject the large errors
     - ``recordings_errors``
     -
     - yes
   * - Reject a very strong coupling
     - ``recordings_coupling``
     -
     - yes
   * - Reject the shots with a weak current
     - ``recordings_current``
     -
     - yes
   * - Leave out the first or the last repeats
     - ``recordings_ends``
     -
     - yes
   * - Leave out the repeats that disagree
     - ``recordings_repeats``
     -
     - yes

"By the method" means that :class:`~watex.SSIP` always does it, from the recordings.

A line with errors
------------------

The data of this page are simulated, so the true phases are known. The ground has a zone that polarizes strongly. We add
a coupling that grows with the frequency and with the length of the cables, a spike of 30 mrad in 1 percent of the
values, and strong noise in one measurement of 25.

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> from watex.survey import SpectralSurvey
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> m = mesh.fill(0.05)
   >>> m[mesh.box(x=(45, 70), depth=(3, 12))] = 0.3
   >>> ground = wx.SpectralGround2D(mesh, 100, m, 0.1, 0.4)
   >>> band = np.geomspace(0.1, 100, 10)
   >>> true = ground.simulate(plan, band, noise=0, phase_noise=0)
   >>> good = ground.simulate(plan, band, random_state=0)
   >>> random = np.random.default_rng(0)
   >>> place = plan.to_frame()
   >>> length = (place["m"] - place["b"]).abs().to_numpy()
   >>> phase = good.phase + np.outer(length, band / 100)
   >>> phase += 30 * (random.random(phase.shape) < 0.01)
   >>> phase[::25] += random.normal(0, 10, phase[::25].shape)
   >>> line = SpectralSurvey(
   ...     {
   ...         f: survey.with_data(phase=phase[:, i])
   ...         for i, (f, survey) in enumerate(zip(band, good.surveys))
   ...     }
   ... )

At 100 Hz, half of the phases are wrong by 30 mrad or more, which is more than the phase of the rock itself.

.. code-block:: pycon

   >>> before = np.abs(line.phase - true.phase)
   >>> print(f"{np.median(before[:, -1]):.0f} mrad")
   30 mrad

Correct the spikes first
------------------------

A spike touches one frequency, and the others are still good. ``spectral_spikes`` compares each value with a smooth curve
through the other ones, and replaces it if it is too far. Do it before ``spectral_rough``, which rejects the whole
measurement.

.. code-block:: pycon

   >>> work = wx.DataProcessor().fit(line)
   >>> work = work.apply("spectral_spikes").apply("spectral_rough")
   >>> for note in work.history_["note"]:
   ...     print(note)
   27 value(s) replaced in 26 measurement(s).
   12 spectra rejected. The usual jump is 0.58 mrad.

``limit`` is counted in usual jumps of the line, so the same number works for good and for noisy instruments. Less finds
smaller spikes, but also corrects good values. The two ends of the band have neighbors on one side only, so their limit
is wider by itself, and a small spike at the highest frequency can stay.

Remove the coupling of the cables
---------------------------------

In a narrow band, the phase of a rock is almost a straight line against the logarithm of the frequency, and the coupling
is a short series of powers of the frequency. Song used this difference to separate them:

.. paper:: Song (1984)
   :doi: 10.1071/EG984099

   Song, L. (1984). A new IP decoupling scheme. *Exploration Geophysics*, **15**, 99-112.

WATex keeps the idea, with the Cole-Cole model (:ref:`theory-cole-cole`) in place of the straight line, so that a wide
band is described too, and only the first power for the coupling:

.. math::
   :label: eq-phase-and-coupling

   \varphi(f) = \varphi_{rock}(f) + b f

Here :math:`\varphi` is the measured phase (mrad), :math:`f` the frequency (Hz) and :math:`b` the coupling (mrad for each
hertz), positive or negative. The step subtracts :math:`b f`.

.. code-block:: pycon

   >>> work = work.apply("spectral_coupling")
   >>> print(work.history_["note"].iloc[-1])
   Coupling removed from 224 of 234 measurements, usually 30.4 mrad at 100 Hz.
   >>> use = work.table_["use"].to_numpy()
   >>> after = np.abs(work.data_.phase - true.phase[use])
   >>> print(f"{np.median(after[:, -1]):.1f} mrad")
   0.5 mrad

.. figure:: /images/user_guide/processing_spectra.png
   :alt: Phase against frequency for two measurements before and after the steps, and the usual error at each frequency.
   :align: center
   :width: 100%

   Left: a spike and the coupling. Center: a measurement with too much noise. Right: the usual error before and after.

On the left, the gray curve leaves the true one at 10 Hz and rises: this is the coupling. Its spike is gone after the
correction, and the blue curve follows the truth. In the center, the phase jumps up and down without any order, and no
curve can be trusted, so the measurement is rejected. On the right, the error at 100 Hz falls from 30 mrad to less than
1 mrad, close to the noise of the instrument.

The step changes a measurement only if the coupling explains it much better than a rock alone. This is the option
``sure``. With less, a weaker coupling is removed, but a part of the phase of the rock can be lost with it.

.. warning::

   A rock that relaxes faster than the highest frequency gives a phase that also grows in proportion to the frequency. No
   correction can separate it from the coupling. Look at the change with the length of the cables: the coupling grows
   with it, and the rock does not.

The equation has only the first power. For long cables or a conductive ground, the next one counts at high frequencies.
Then leave out the highest frequencies with ``frequencies``, before this step.

Smooth, and give the errors
---------------------------

``spectral_smooth`` moves the phases to the curve of the rock and of what is left of the coupling. ``spectral_errors``
then gives each phase an error: the precision of the instrument, a part of the phase, and how much the spectrum jumps.
The inversion gives less weight to a phase with a large error. After smoothing the jumps have gone, so give the errors
first.

.. code-block:: pycon

   >>> work = work.apply("spectral_errors").apply("spectral_smooth")
   >>> work.data_.phase_error.shape == work.data_.phase.shape
   True
   >>> left = np.abs(work.data_.phase - true.phase[use])
   >>> print(f"{np.median(after):.2f} then {np.median(left):.2f} mrad")
   0.36 then 0.25 mrad

Smoothing is not always useful. The curve has one relaxation, so a rock with two of them loses a little of its detail.
Leave it out if you look for the relaxation time and the phases are already good.

Sign, shift and delay
---------------------

WATex uses negative phases for a polarized ground. Some instruments write them positive, and two exchanged cables add a
half turn (3142 mrad). ``spectral_sign`` corrects both. If a test on a resistor, which must give 0, shows a phase,
``spectral_shift`` removes it. ``delay`` is for a voltage recorded a little after the current.

.. code-block:: pycon

   >>> turned = SpectralSurvey(
   ...     {
   ...         f: survey.with_data(phase=-survey.data["phase"])
   ...         for f, survey in zip(band, good.surveys)
   ...     }
   ... )
   >>> sign = wx.DataProcessor(["spectral_sign"]).fit(turned)
   >>> print(sign.history_["note"][0])
   Sign changed. 0 spectra turned by a half turn.
   >>> sign = sign.apply("spectral_shift", delay=0.02)
   >>> print(sign.history_["note"][1])
   Phases changed by 0.0126 mrad at the lowest frequency and 12.6 mrad at the highest.

Power lines
-----------

The electric network adds its own voltage at 50 Hz, or 60 Hz in some countries, and at the multiples of this frequency.
``spectral_mains`` leaves out the measured frequencies that are too close, and says which ones.

.. code-block:: pycon

   >>> near = ground.simulate(plan, [1, 5, 25, 50, 150], random_state=0)
   >>> clean = wx.DataProcessor(["spectral_mains"]).fit(near)
   >>> print(clean.history_["note"][0])
   2 frequencies left out: 50, 150 Hz.

For another bad frequency, name it: ``apply("spectral_remove", values="25")``.

Recordings of SSIP
------------------

A recording repeats the same signal many times, so the repeats can check each other. ``recordings_repeats`` leaves out the
repeats that differ from the others of the same shot, for example during a storm. It needs more than 3 repeats, and always
leaves 3. Here are four shots over a ground of 100 ohm.m with a phase of -15 mrad, and one repeat that a machine
disturbed.

.. code-block:: pycon

   >>> from watex.survey import Shot, SpreadSpectrumSurvey
   >>> band = 0.0625 * np.arange(1, 17)
   >>> slope = 2 / np.pi * np.log(band) + 1j
   >>> shots = []
   >>> for a in (0.0, 10, 20, 30):
   ...     m = a + np.arange(20.0, 90, 10)
   ...     size = 100 / (2 * np.pi) * (1 / (m - a) - 1 / (m + 10 - a))
   ...     voltage = np.outer(size, np.exp(-0.015 * slope))[:, None]
   ...     noise = random.normal(0, 0.002, (2, 7, 12, 16))
   ...     voltage = voltage * (1 + noise[0] + 1j * noise[1])
   ...     shots.append(
   ...         Shot(
   ...             f"at {a:g} m",
   ...             a,
   ...             np.inf,
   ...             m,
   ...             m + 10,
   ...             band,
   ...             np.ones((12, 16), dtype=complex),
   ...             voltage,
   ...         )
   ...     )
   >>> shots[1].voltage[:, 4] *= 1 + 0.1 * random.normal(size=(7, 16))
   >>> files = wx.DataProcessor().fit(SpreadSpectrumSurvey(shots))
   >>> files = files.apply("recordings_repeats")
   >>> print(files.history_["note"][0])
   1 of 48 repeats left out.

The errors come from the differences between the repeats that are left. ``recordings_errors`` rejects the measurements
where they are too large, 10 percent of the resistance or 10 mrad if you change nothing.

.. code-block:: pycon

   >>> files = files.apply("recordings_errors")
   >>> files.n_data_, files.n_rejected_
   (28, 0)
   >>> files.data_
   SpreadSpectrumSurvey(4 shots, 28 measurements, 16 frequencies from 0.0625 to 1 Hz)

Give ``files.data_`` to :class:`~watex.SSIP`, which removes the coupling and finds the section. SSIP needs 8 frequencies
or more after ``frequencies``, because it averages them in groups.

How these steps were tested
---------------------------

The tests use simulated spectra only, with very different rocks, 6 to 15 frequencies and noise of 0.3 and 1 mrad. On good
data, each step that rejects took less than 2 percent of the measurements, also for rocks with two relaxations. On data
with errors, ``spectral_rough`` found at least 95 percent of the spectra with strong noise. ``spectral_spikes`` found 79 to
100 percent of the spikes of 20 to 40 mrad with 10 or 15 frequencies, but only 66 to 89 percent with 6.
Look at the result with ``plot`` before the inversion.

.. code-dropdown:: /../scripts/generate_user_guide_processing_spectra.py
   :language: python
   :title: View the script of the figure on this page
