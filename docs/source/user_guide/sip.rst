.. _guide-sip:

Follow the polarization with the frequency
==========================================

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
     phase_misfit  1.11 mrad
     known         0.5107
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
   0        0.0         99.1  -67.8
   1        0.2         99.1  -78.6
   2        0.5         99.1  -76.0
   3        1.5         99.1  -61.7
   4        5.0         99.1  -43.1
   5       15.0         99.1  -28.4
   6       50.0         99.1  -17.1
   7      100.0         99.1  -13.1

.. figure:: /images/user_guide/sip_two_spectra.png
   :alt: Two phase curves with their peaks at 0.2 Hz and near 10 Hz.
   :align: center
   :width: 95%

   The slow zone has its peak near 0.2 Hz, and the fast one near 10 Hz.

These spectra also show the condition of the method. With frequencies from 0.1
to 1 Hz only, both curves would be parts of a slope and their peaks would be
unknown. Plan at least two decades of frequency, around the times that you
expect. :ref:`guide-sip-frequencies` compares three choices on this line.

Several files, one for each frequency
-------------------------------------

Instruments often write one file for each frequency. Give a name with a star,
or say which file has which frequency:

.. code-block:: pycon

   >>> sip.fit("line1_F*.dat")  # doctest: +SKIP
   >>> sip.fit({0.1: "a.dat", 1: "b.dat", 10: "c.dat"})  # doctest: +SKIP

.. _guide-ssip:

From the raw signals of an instrument
-------------------------------------

To measure many frequencies one after the other takes hours. Spread-spectrum
instruments send one signal that holds them all. :class:`~watex.SSIP` starts
from the recordings (``.SRS`` files) and does what comes before the inversion:

.. code-block:: pycon

   >>> ssip = wx.SSIP().fit("line1/*.SRS")  # doctest: +SKIP
   >>> ssip.processor_.table_  # doctest: +SKIP
   >>> ssip.plot_signal(a=540, m=860)  # doctest: +SKIP

It compares the voltage with the current at each frequency, takes the errors
from the repeats of the signal, and removes the :term:`coupling` between the
cables. The table holds one resistance and one phase for each measurement, with
their errors. ``plot_signal`` shows one of them, and how much of its phase came
from the cables. :ref:`guide-ssip-cables` follows a whole line, with and without the
correction.

For another instrument, :func:`watex.processing.shot_from_signals` makes the same
spectra from the recorded currents and voltages.

.. warning::

   The coupling between the cables grows with the frequency and with the length
   of the line. For long lines it can be larger than the signal of the ground,
   and no correction is perfect. Measure some points twice, and trust the short
   distances first.

Go further
----------

.. toctree::
   :maxdepth: 1

   sip_frequencies
   ssip_cables

.. code-dropdown:: /../scripts/generate_user_guide_sip.py
   :language: python
   :title: View the script of the figures on this page
