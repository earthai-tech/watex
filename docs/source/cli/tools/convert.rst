.. _cli-convert:

watex convert: a file for another program
=========================================

.. rst-class:: wx-app-lead

Write an ERT or IP file for RES2DINV, RES3DINV, pyGIMLi, BERT, SimPEG or the programs of UBC-GIF. The end of the new name
chooses the format.

First run
---------

.. code-block:: console

   $ watex example ip line.csv
   Written: line.csv
   $ watex convert line.csv line.dat
   378 measurements with 32 electrodes: resistivity, chargeability
   Written: line.dat
   $ watex convert line.dat line.ohm
   378 measurements with 32 electrodes: resistivity, chargeability
   Written: line.ohm

The new file is read again, and the command says what it holds.

Formats
-------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - End of the name
     - Program
   * - ``.dat``
     - RES2DINV, or RES3DINV with ``--site``
   * - ``.ohm``, ``.data``
     - pyGIMLi and BERT
   * - ``.obs``
     - SimPEG and UBC-GIF
   * - ``.csv``
     - A table

What a file can not hold
------------------------

A warning says what stays behind:

.. code-block:: console

   $ watex convert line.csv line.obs
   watex: warning: This file of UBC-GIF can not hold the chargeability. The rest was written.
   378 measurements with 32 electrodes: resistivity
   Written: line.obs

Sites in 3D
-----------

Add ``--site`` when the electrodes are not on one line:

.. code-block:: bash

   watex convert --site site.dat site.ohm

Options
-------

.. cli-options:: convert

.. seealso::

   :ref:`guide-exchange`, to send the objects themselves in Python.
