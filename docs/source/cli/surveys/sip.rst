.. _cli-sip:

watex sip: phase at several frequencies
=======================================

.. rst-class:: wx-app-lead

Find the phase of the ground at several frequencies and, where the data allow it, its relaxation
time.

First run
---------

.. code-block:: console

   $ watex example sip line.csv
   Written: line.csv
   $ watex sip line.csv --view phase,relaxation_time --figure zones.png
   Spectral induced polarization
     misfit        1.785 %
     abs_error     1.343 %
     phase_misfit  1.693 mrad
     known         0.2857
     n_data        234
     n_doubtful    0
     n_iter        1
     (note: The phases agree with the change of the amplitude between
      frequencies, within 1.1 mrad for half of the measurements. So most of the
      phase comes from the ground.)
   Written: zones.png

The example is **simulated**, at 0.05, 0.5, 5 and 50 Hz. Two zones have the same resistivity and the
same chargeability. Only their relaxation time differs: 1 s on the left, 0.03 s on the right.

.. figure:: /images/cli/sip_zones.png
   :alt: Phase section with two zones, above their relaxation times.
   :align: center
   :width: 100%

   Both zones have a phase. Their relaxation time separates them, and stays blank where it is unknown.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``misfit``
     - Misfit of the resistivity
   * - ``phase_misfit``
     - Misfit of the phases (mrad)
   * - ``known``
     - Part of the section where the relaxation time is known. 0 means nowhere.

What the command does
---------------------

1. It finds the resistivity section from all the frequencies.
2. It finds one section of the phase for each frequency. Measurements that jump from one frequency to the next
   get a larger error.
3. In each block, it looks for the Cole-Cole curve that follows the phases: its chargeability, its relaxation time and
   its exponent.
4. It keeps the relaxation time only where the frequencies fix it. ``known`` is the part of the section where this is
   true.

The files
---------

Three forms are read:

- one table with a column ``frequency`` (Hz), as in the example;
- one Res2dinv file for each frequency, with their names one after the other;
- the same files, with a star in place of what changes. Keep the quotes.

.. code-block:: bash

   watex sip "L1_F*.dat" --topography elevation.csv --figure phase.png

One frequency
-------------

The phases are drawn at their middle value over the frequencies. ``--frequency`` draws the nearest
one:

.. code-block:: console

   $ watex sip line.csv --view measured,phase --frequency 5 --figure five.png
   Spectral induced polarization
     misfit        1.785 %
     abs_error     1.343 %
     phase_misfit  1.693 mrad
     known         0.2857
     n_data        234
     n_doubtful    0
     n_iter        1
     (note: The phases agree with the change of the amplitude between
      frequencies, within 1.1 mrad for half of the measurements. So most of the
      phase comes from the ground.)
   Written: five.png

.. figure:: /images/cli/sip_five.png
   :alt: Measured phase and phase of the ground at 5 Hz.
   :align: center
   :width: 100%

   At 5 Hz, the zone on the right is the stronger one.

Origin of the phase
-------------------

Cables and electrodes also make a phase. A ground that has a phase must also lose resistivity when the frequency rises, by an
amount that is known. The command compares the two, and the note gives the answer. When they do not agree, the phase
comes from the instrument or from the cables, so do not interpret it.

Views of the figure
-------------------

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - View
     - What it shows
   * - ``phase``
     - The phase of the ground. This is the default.
   * - ``measured``, ``calculated``
     - The apparent phase
   * - ``normalized``
     - The phase divided by the resistivity, close to the amount of clay
   * - ``relaxation_time``
     - Time of the grains or of the pores (s), blank where it is unknown
   * - ``chargeability``, ``frequency_exponent``
     - The two other values of the Cole-Cole curve
   * - ``section``, ``measured_resistivity``, ``calculated_resistivity``
     - The resistivity
   * - ``misfit``, ``coverage``
     - To judge the section

.. code-block:: console

   $ watex sip line.csv --view section,normalized --figure normalized.png --table blocks.csv
   Spectral induced polarization
     misfit        1.785 %
     abs_error     1.343 %
     phase_misfit  1.693 mrad
     known         0.2857
     n_data        234
     n_doubtful    0
     n_iter        1
     (note: The phases agree with the change of the amplitude between
      frequencies, within 1.1 mrad for half of the measurements. So most of the
      phase comes from the ground.)
   Written: blocks.csv
   Written: normalized.png

.. figure:: /images/cli/sip_normalized.png
   :alt: Resistivity section, above the normalized phase.
   :align: center
   :width: 100%

   The resistivity shows nothing, because it is the same everywhere. The normalized phase shows both zones.

The table of blocks
-------------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Column
     - Meaning
   * - ``x``, ``depth``, ``elevation``
     - Centre of the block (m)
   * - ``resistivity``, ``coverage``
     - As in :ref:`watex ert <cli-ert>`
   * - ``phase``, ``normalized``
     - Middle phase over the frequencies (mrad), and the same divided by the resistivity
   * - ``chargeability``, ``relaxation_time``, ``frequency_exponent``
     - The Cole-Cole curve
   * - ``known``
     - ``True`` where the relaxation time can be used

Keep only the rows with ``known`` before you draw the relaxation times. The others hold a number too, but the data do
not fix it.

Options
-------

.. cli-options:: sip

The same in Python
------------------

.. code-block:: python

   import watex as wx

   sip = wx.SIP(phase_error=1.0)
   sip.fit("line.csv")
   print(sip.summary())
   sip.plot(["phase", "relaxation_time"])
   sip.plot_spectrum(x=55, depth=8)   # only in Python

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``Column 'frequency' not found``
     - The file has one frequency: use :ref:`watex ip <cli-ip>`.
   * - ``The relaxation time is not known in any block``
     - The frequencies are too close to each other. Use the phase only, or measure over two decades or more.
   * - The phase changes sign from one block to the next
     - The noise is larger than ``--phase-error``. Raise it.

.. seealso::

   :ref:`guide-sip` explains the method, and :ref:`guide-sip-frequencies` the choice of the frequencies.
