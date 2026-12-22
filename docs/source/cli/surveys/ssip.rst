.. _cli-ssip:

watex ssip: raw SSIP recordings
===============================

.. rst-class:: wx-app-lead

Find the section of the phase from the raw recordings of a spread-spectrum instrument, the ``.SRS``
files.

First run
---------

WATex holds no recording, so these commands need your own files. Give a folder, or the files with a
star:

.. code-block:: bash

   watex check ssip "L1/*.SRS"
   watex ssip "L1/*.SRS" --topography elevation.csv --view section,phase --figure L1.png

The first command lists what is in the files without any inversion: the electrodes, the frequencies,
the resistances and the phases. The second one takes several minutes for a long line, and ``-v``
follows it.

What it does
------------

1. It reads the spectrum of the current and of each channel, for each repeat of the signal.
2. It removes the repeats that do not agree with the others, and finds the error of each phase.
3. It removes the coupling between the cables. ``--no-remove-coupling`` keeps it, to compare.
4. It averages the frequencies in ``--n-bands`` groups.
5. It finds the sections, as :ref:`watex sip <cli-sip>` does, and has the same views.

The far electrode
-----------------

The second current electrode is taken as very far. When it is near the line, give its position
with ``--b``, because the position written in the files is often only a default value:

.. code-block:: bash

   watex ssip "L1/*.SRS" --b -2500 --figure L1.png

Settings to look at first
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - When to change it
   * - ``--n-bands``
     - More groups show the change with the frequency better, but each one is noisier. Two or three are enough for a noisy line.
   * - ``--phase-error``
     - Raise it when the phase section is full of small spots.
   * - ``--no-remove-coupling``
     - Only to see how strong the coupling is. Do not interpret this section.
   * - ``--error``
     - As in :ref:`watex ert <cli-ert>`

Effect of the cables
--------------------

Run the command twice, and compare the figures:

.. code-block:: bash

   watex ssip "L1/*.SRS" --view measured,phase --figure clean.png
   watex ssip "L1/*.SRS" --view measured,phase --no-remove-coupling --figure raw.png

Near the current, both must be the same. Far from it, a large difference means that the cables decide the phase there,
even after the correction. Use the resistivity in this part, not the phase.

Before a long calculation
-------------------------

1. Run ``watex check ssip`` on the folder, and look for a missing file or a resistance that is zero.
2. Run the command on a part of the line, such as ``"L1/*N1*.SRS"``.
3. Run it on the whole line, with ``-v`` and ``--table``, so that nothing is lost.

Files that SipProc wrote
------------------------

The ``.dat`` files that SipProc writes for Res2dinv, one for each frequency, are read by
:ref:`watex sip <cli-sip>`. Use them when the recordings are lost, or to compare the two ways:

.. code-block:: bash

   watex sip "L1_F*.dat" --topography elevation.csv --view section,phase --figure sipproc.png

Options
-------

.. cli-options:: ssip

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ssip = wx.SSIP(n_bands=4)
   ssip.fit("L1/*.SRS", topography="elevation.csv")
   print(ssip.summary())
   ssip.plot(["section", "phase"])
   ssip.plot_signal(a=540, m=860)     # only in Python

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``No file matches``
     - Keep the quotes around the name with a star, and check the folder.
   * - Many phases have the wrong sign far from the current
     - The coupling between the cables is strong there. These phases get a large error, so they count little.

.. seealso::

   :ref:`guide-ssip` explains the method, and :ref:`guide-ssip-cables` the coupling between the cables.
