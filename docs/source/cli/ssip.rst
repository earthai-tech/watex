.. _cli-ssip:

watex ssip
==========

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
5. It finds the sections, as :ref:`cli-sip` does, and has the same views.

The far electrode
-----------------

The second current electrode is taken as very far. When it is near the line, give its position
with ``--b``, because the position written in the files is often only a default value:

.. code-block:: bash

   watex ssip "L1/*.SRS" --b -2500 --figure L1.png

Options
-------

.. cli-options:: ssip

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
