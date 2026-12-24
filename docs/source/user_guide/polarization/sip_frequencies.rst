.. _guide-sip-frequencies:

SIP: Choice of the frequencies
==============================

A low frequency takes time. One period at 0.05 Hz lasts 20 seconds, and an instrument needs
several of them for each measurement. This page shows what each frequency brings, so that the
team pays only for what it needs.

Position of the phase peak
--------------------------

The phase is strongest near one frequency, which depends on the :term:`relaxation time`
:math:`\tau`:

.. math::
   :label: eq-peak-frequency

   f_{peak} \approx \frac{1}{2 \pi \tau}

With :math:`\tau` in seconds, the frequency is in hertz. The two zones of :ref:`guide-sip` have
1 s and 0.03 s, so their peaks are near 0.2 and 5 Hz. Simulate the same line, and measure it
with three choices:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=24)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> left = mesh.box(x=(25, 45), depth=(3, 12))
   >>> right = mesh.box(x=(70, 90), depth=(3, 12))
   >>> m, time = mesh.fill(0.02), mesh.fill(0.1)
   >>> m[left | right] = 0.25
   >>> time[left], time[right] = 1, 0.03
   >>> ground = wx.SpectralGround2D(mesh, 100, m, time)
   >>> choices = {
   ...     "narrow": [0.1, 0.2, 0.5, 1],
   ...     "high": [1, 3, 10, 30, 100],
   ...     "wide": [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100],
   ... }
   >>> results = {
   ...     name: wx.SIP().fit(ground.simulate(plan, f, random_state=0))
   ...     for name, f in choices.items()
   ... }

``relaxation_`` holds, for each block, the shortest and the longest time that explain its phases.
Look at them in the middle of the two zones:

.. code-block:: pycon

   >>> def block(sip, x):
   ...     table = sip.section_
   ...     return ((table["x"] - x).abs() + (table["depth"] - 7).abs()).idxmin()
   >>> for name, sip in results.items():
   ...     for x in (35, 80):
   ...         best = sip.relaxation_.loc[block(sip, x)]
   ...         low, high = best["low"], best["high"]
   ...         print(f"{name:6} {x} m: {low:.2g} to {high:.2g} s, known {best['known']}")
   narrow 35 m: 0.59 to 3.1 s, known True
   narrow 80 m: 0.028 to 0.15 s, known False
   high   35 m: 0.43 to 0.88 s, known False
   high   80 m: 0.02 to 0.042 s, known True
   wide   35 m: 0.73 to 2 s, known True
   wide   80 m: 0.023 to 0.037 s, known True

The true times are 1 s at 35 m and 0.03 s at 80 m. The narrow choice holds the peak of
the left zone, so it knows this time, but with the widest interval. The right zone peaks outside of its frequencies.
The high choice finds the right zone only. The wide one finds both.

.. figure:: /images/user_guide/sip_three_bands.png
   :alt: Phase curves of two blocks, seen with three choices of frequencies.
   :align: center
   :width: 95%

   The spectra of the left zone (top) and of the right zone (bottom), with the narrow, high
   and wide choices. The line is the model of Cole and Cole, drawn only where the relaxation
   time is known. It needs both sides of the peak.

Measure about one decade on each side of the peak that you expect. If you do not know it,
measure a few points of the line with many frequencies first, and then the line with the
ones that count.

.. _guide-sip-short-long:

Short or long time, from a narrow band
--------------------------------------

A narrow band often misses the relaxation time, but it can show on which side of the band the peak is. The column ``relaxation`` says
``"short"`` or ``"long"`` when all the times that explain a block are on one side of the middle of the band:

.. code-block:: pycon

   >>> narrow = results["narrow"]
   >>> print(f"{narrow.relaxation_middle_:.2g} s")
   0.5 s
   >>> for x in (35, 80):
   ...     print(x, "m:", narrow.section_["relaxation"][block(narrow, x)])
   35 m: long
   80 m: short
   >>> ax = narrow.plot("relaxation")

Coarse grains of sulfide have a longer time than fine ones, so this can separate two polarized zones. The table shows how often a band
gives an answer, for 600 simulated spectra with an error of 1.5 mrad. The answer *short or long* was right each time:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Frequencies
     - Time is known
     - Short or long is known
   * - 0.16 to 0.9 Hz, 4 values
     - 6%
     - 46%
   * - 0.1 to 10 Hz, 7 values
     - 49%
     - 76%
   * - 0.01 to 10 Hz, 7 values
     - 71%
     - 81%
   * - 0.1 to 100 Hz, 10 values
     - 75%
     - 85%

Each spectrum had one peak, as in the model of Cole and Cole. A real ground can have several, so check the answer on core samples. The table comes from
``docs/scripts/study_sip_bands.py``.

Results of a narrow band
------------------------

The relaxation time is lost, but the polarized zones are not. All three choices find them. For
clay, a few frequencies are enough, and :ref:`IP <guide-ip>` with one is cheaper still.

There is one trap when you compare two lines. The column ``phase`` is the middle over the
frequencies that were measured, so it changes with the choice:

.. code-block:: pycon

   >>> for name, sip in results.items():
   ...     row = block(sip, 35)
   ...     middle = sip.section_["phase"][row]
   ...     same = sip.phases_[1.0 if name != "wide" else 1.5][row]
   ...     print(f"{name:6} middle {middle:.0f}, near 1 Hz {same:.0f} mrad")
   narrow middle -73, near 1 Hz -66 mrad
   high   middle -30, near 1 Hz -66 mrad
   wide   middle -53, near 1 Hz -64 mrad

The ground is the same. Compare two lines at one frequency that they share, with ``phases_`` or
with ``sip.plot("phase", frequency=1)``.

.. important::

   A relaxation time says something about the size of the grains and of the pores, not about
   the water. Use it with a borehole or with samples. :ref:`guide-petrophysics` goes from the
   spectrum to the permeability, and says how uncertain it is.

.. code-dropdown:: /../scripts/generate_user_guide_sip_frequencies.py
   :language: python
   :title: View the script of the figure on this page
