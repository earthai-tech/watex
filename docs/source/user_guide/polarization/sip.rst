.. _guide-sip:

Spectral induced polarization (SIP)
===================================

IP gives one number for the polarization. Spectral induced polarization
(:term:`SIP`) measures it at several frequencies. Large grains and pores take
more time to release their charges than small ones, so the frequency at which
the polarization is strongest tells something about their size. This time is the
:term:`relaxation time`.

The example has two zones with the same resistivity and the same strength. Only
their relaxation times differ: 1 s on the left and 0.03 s on the right.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=24, spacing=5
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> left = mesh.box(x=(25, 45), depth=(3, 12))
   >>> right = mesh.box(x=(70, 90), depth=(3, 12))
   >>> m, time = mesh.fill(0.02), mesh.fill(0.1)
   >>> m[left | right] = 0.25
   >>> time[left], time[right] = 1, 0.03
   >>> ground = wx.SpectralGround2D(mesh, 100, m, time)
   >>> frequencies = [0.05, 0.15, 0.5, 1.5, 5, 15, 50, 100]
   >>> line = ground.simulate(plan, frequencies, random_state=0)
   >>> sip = wx.SIP().fit(line)
   >>> print(sip.summary())
   Spectral induced polarization
     misfit        1.785 %
     abs_error     1.343 %
     phase_misfit  1.112 mrad
     known         0.5143
     n_data        234
     n_doubtful    0
     n_iter        1
     (note: The phases agree with the change of the amplitude between frequencies, within 0.8 mrad for half of the measurements. So most of the phase comes from the ground.)

The note at the end is a check of the data. A ground that polarizes also changes
its resistivity with the frequency, in a way that can be calculated. When the
two do not agree, the phases come from something else, usually the cables.

.. figure:: /images/user_guide/sip_relaxation_time.png
   :alt: Two zones with the same phase and different relaxation times.
   :align: center
   :width: 95%

   The phase shows two equal zones. The relaxation time separates them.

The lower view has points instead of colors where the data do not give the
relaxation time everywhere. ``known`` holds the same answer for each block, and
``known_`` the part of the section where it is true. The values in the middle of
the two zones are close to the truth:

.. code-block:: pycon

   >>> section = sip.section_
   >>> for x in (35, 80):
   ...     near = (section["x"] - x).abs() + (section["depth"] - 7).abs()
   ...     block = section.loc[near.idxmin()]
   ...     print(x, "m:", round(block["relaxation_time"], 3), "s")
   35 m: 1.053 s
   80 m: 0.026 s

``spectrum`` gives the phase of one block at each frequency, and
``plot_spectrum`` draws it with its model:

.. code-block:: pycon

   >>> sip.spectrum(x=35, depth=7).round(1)
      frequency  resistivity  phase
   0        0.0         99.1  -70.3
   1        0.2         99.1  -81.4
   2        0.5         99.1  -79.2
   3        1.5         99.1  -63.7
   4        5.0         99.1  -44.5
   5       15.0         99.1  -28.9
   6       50.0         99.1  -17.6
   7      100.0         99.1  -13.2

.. figure:: /images/user_guide/sip_two_spectra.png
   :alt: Two phase curves with their peaks at 0.2 Hz and near 10 Hz.
   :align: center
   :width: 95%

   The slow zone has its peak near 0.2 Hz, and the fast one near 10 Hz.

These spectra also show the condition of the method. With frequencies from 0.1
to 1 Hz only, both curves would be parts of a slope and their peaks would be
unknown. Plan at least two decades of frequency, around the times that you
expect. :ref:`guide-sip-frequencies` compares three choices on this line.

Files of a survey
-----------------

Instruments often write one file for each frequency. Give a name with a star,
or say which file has which frequency:

.. code-block:: pycon

   >>> sip.fit("line1_F*.dat")  # doctest: +SKIP
   >>> sip.fit({0.1: "a.dat", 1: "b.dat", 10: "c.dat"})  # doctest: +SKIP

To measure all the frequencies at once, with the raw signals of an instrument, see
:ref:`guide-ssip`.

Effect of the frequency
-----------------------

A single frequency gives a wrong idea of the two zones. ``frequency`` chooses the one to draw, and the table ``phases_``
has a column for each of them:

.. code-block:: pycon

   >>> deep = section["depth"].between(4, 11)
   >>> for name, x in {"slow": (27, 43), "fast": (72, 88)}.items():
   ...     zone = deep & section["x"].between(*x)
   ...     phase = sip.phases_[zone].median()
   ...     print(name, phase.round(0).astype(int).tolist())
   slow [-57, -65, -61, -49, -35, -24, -15, -12]
   fast [-17, -26, -40, -53, -62, -62, -50, -41]
   >>> ax = sip.plot("phase", frequency=100)

.. figure:: /images/user_guide/sip_three_frequencies.png
   :alt: The phase section at 0.05, 5 and 100 Hz.
   :align: center
   :width: 95%

   The phase at 0.05, 5 and 100 Hz, with the same colors. At 0.05 Hz the left zone is the strongest, at 100 Hz the right one.
   The ground is the same.

At 0.05 Hz, somebody would drill or avoid the left zone. At 100 Hz, the right one. Both are polarized with the same strength, and only their time
differs. This is why an IP survey at one frequency must never be compared with a survey at another one.

Cole-Cole parameters
--------------------

WATex describes the spectrum of each block with the model of Cole and Cole, :eq:`eq-cole-cole`:

.. list-table::
   :header-rows: 1
   :widths: 30 18 52

   * - Column of ``section_``
     - Unit
     - What it says
   * - ``resistivity``
     - ohm.m
     - The water and its path, as in ERT
   * - ``chargeability``
     - 0 to 1
     - How strong the polarization is, at all frequencies together
   * - ``relaxation_time``
     - s
     - How long the charges take, which follows the size of the grains or pores
   * - ``frequency_exponent``
     - 0 to 1
     - Near 1 for one size, small for many sizes together

Compare with the ground that was simulated, 0.25 for the chargeability, 0.5 for the exponent, and 1 and 0.03 s:

.. code-block:: pycon

   >>> names = ["chargeability", "relaxation_time", "frequency_exponent"]
   >>> for name, x in {"slow": (27, 43), "fast": (72, 88)}.items():
   ...     zone = deep & section["x"].between(*x)
   ...     low, high = sip.relaxation_[zone][["low", "high"]].median()
   ...     print(name, section[zone][names].median().round(2).tolist())
   ...     print(f"   time between {low:.2g} and {high:.2g} s")
   slow [0.28, 1.05, 0.5]
      time between 0.73 and 1.4 s
   fast [0.27, 0.03, 0.5]
      time between 0.023 and 0.037 s

The chargeability and the exponent are the same in both zones, and the times differ by a factor of 40. The true times are inside
their intervals. ``low`` and ``high`` are the shortest and the longest time that explain the phases of the block.

Spectrum of one block
---------------------

``spectrum`` gives a table that :class:`~watex.petrophysics.ColeCole` can read. The fit of one block, with its intervals, is the number to
write in a report:

.. code-block:: pycon

   >>> import numpy as np
   >>> from watex.petrophysics import ColeCole
   >>> table = sip.spectrum(x=35, depth=7)
   >>> complex_rho = table["resistivity"] * np.exp(1j * table["phase"] / 1000)
   >>> model = ColeCole().fit(table["frequency"], complex_rho)
   >>> model.intervals_.round(2)
                        value     low    high
   resistivity         132.41  121.17  144.69
   chargeability         0.33    0.27    0.39
   relaxation_time       1.19    0.52    2.73
   frequency_exponent    0.49    0.38    0.60

.. figure:: /images/user_guide/sip_against_truth.png
   :alt: Phases of two blocks with the true curves.
   :align: center
   :width: 85%

   Points: the phase of one block in the middle of each zone. Lines: the true ground. The background has the
   same small phase at all frequencies.

The peaks are at the right frequencies, but the points are about a third too high: a smooth section makes the middle of a zone too strong and its
border too weak. So the time is safer than the strength. For the same reason, the interval of the chargeability of this one block, 0.27 to 0.39, misses the
true 0.25. Use the median of the zone, as above, and take the resistivity from the section, which has one value for all
the frequencies.

Quality of the data
-------------------

The same views as for :ref:`IP <guide-ip>` exist here. Look at the measured and the calculated phases first:

.. code-block:: pycon

   >>> figure = sip.plot("all")

.. figure:: /images/user_guide/sip_all_views.png
   :alt: Measured and calculated phases, and the phase of the ground.
   :align: center
   :width: 95%

   Measured phase, calculated phase, and the ground. The values are the middle ones of the eight frequencies.

Then compare the phase with the resistances. A ground that polarizes has a resistance that falls when the frequency grows, and
``expected_phase`` calculates the phase that goes with this fall:

.. code-block:: pycon

   >>> survey = sip.spectral_survey_
   >>> away = survey.phase.mean(axis=1) - survey.expected_phase()
   >>> print(f"half of the measurements: within {np.median(abs(away)):.1f} mrad")
   half of the measurements: within 2.0 mrad

The two agree, so the phases come from the ground. On long lines they often do not:
:ref:`guide-ssip-cables` shows the case.

Views of a line
---------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Name
     - What it shows
   * - ``"phase"``
     - The phase of the ground, the middle one or at ``frequency``
   * - ``"measured"``, ``"calculated"``
     - The apparent phase
   * - ``"normalized"``
     - The quadrature conductivity, which follows the surface of the grains
   * - ``"relaxation"``
     - Where the relaxation time is :ref:`short or long <guide-sip-short-long>`, also with a narrow band
   * - ``"relaxation_time"``, ``"chargeability"``, ``"frequency_exponent"``
     - The numbers of Cole and Cole, only where the time is known
   * - ``"section"``, ``"measured_resistivity"``, ``"calculated_resistivity"``, ``"misfit"``, ``"coverage"``
     - The resistivity, as in :ref:`ERT <guide-ert>`

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``phase_error``
     - 1 mrad
     - 0.3 with a very good instrument, 3 or more on dry ground
   * - ``style``
     - ``"smooth"``
     - ``"blocky"`` for bodies with sharp limits
   * - ``error``, ``robust``, ``flatness``, ``depth``, ``max_iter``
     - as in ERT
     - See :ref:`the options of ERT <guide-ert-settings>`

Complete script for your data
-----------------------------

This script reads one file for each frequency, writes the views, the spectra at the places that you name, and a table:
``python study_sip.py 0.1=a.dat 1=b.dat 10=c.dat --at 35,7 --at 80,7``. Without files, it uses the line of this page.

.. code-dropdown:: /../scripts/study_sip.py
   :language: python
   :title: View the script: study_sip.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   sip_frequencies

.. code-dropdown:: /../scripts/generate_user_guide_sip.py
   :language: python
   :title: View the script of the figures on this page
