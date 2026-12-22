.. _cli-sip:

watex sip
=========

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

Options
-------

.. cli-options:: sip

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``Column 'frequency' not found``
     - The file has one frequency: use :ref:`cli-ip`.
   * - ``The relaxation time is not known in any block``
     - The frequencies are too close to each other. Use the phase only, or measure over two decades or more.

.. seealso::

   :ref:`guide-sip` explains the method, and :ref:`guide-sip-frequencies` the choice of the frequencies.
