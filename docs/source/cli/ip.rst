.. _cli-ip:

watex ip
========

.. rst-class:: wx-app-lead

Find the section of the polarization under a line. It separates clay from salt water, which can
have the same resistivity.

First run
---------

.. code-block:: console

   $ watex example ip line.csv
   Written: line.csv
   $ watex ip line.csv --view section,ip --figure clay.png
   Induced polarization
     misfit         3.071 %
     abs_error      3.615 %
     ip_misfit      0.5396
     n_data         378
     n_doubtful     20
     n_ip_doubtful  14
     n_iter         8
   Written: clay.png

The example is **simulated**. Two bodies have 30 ohm.m: clay between 35 and 60 m, with 60 mV/V, and
salt water between 95 and 120 m, with 5 mV/V.

.. figure:: /images/cli/ip_clay.png
   :alt: Resistivity section with two conductors, above a chargeability section with only one.
   :align: center
   :width: 100%

   The resistivity shows two conductors. Only the clay is polarized.

The results are those of :ref:`cli-ert`, with two more:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``ip_misfit``
     - Difference between the measured and the calculated polarization, in mV/V or in mrad
   * - ``n_ip_doubtful``
     - Number of polarizations that do not fit the others

The file
--------

The same as for :ref:`cli-ert`, with a ``chargeability`` (mV/V) or a ``phase`` (mrad) for each
measurement. Res2dinv files with IP are read too.

Views of the figure
-------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - View
     - What it shows
   * - ``ip``
     - The chargeability or the phase of the ground. This is the default.
   * - ``measured``, ``calculated``
     - Its apparent value
   * - ``normalized``
     - The polarization divided by the resistivity, close to the amount of clay
   * - ``section``
     - The resistivity
   * - ``measured_resistivity``, ``calculated_resistivity``
     - The apparent resistivity
   * - ``misfit``, ``ip_misfit``, ``coverage``
     - To judge the section

.. code-block:: console

   $ watex ip line.csv --view measured,normalized --figure normalized.png
   Induced polarization
     misfit         3.071 %
     abs_error      3.615 %
     ip_misfit      0.5396
     n_data         378
     n_doubtful     20
     n_ip_doubtful  14
     n_iter         8
   Written: normalized.png

.. figure:: /images/cli/ip_normalized.png
   :alt: Measured chargeability, above the normalized chargeability.
   :align: center
   :width: 100%

   The measured chargeability, and the normalized one of the ground. The salt water appears a little, because its resistivity is low.

Options
-------

.. cli-options:: ip

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``This survey has no chargeability and no phase``
     - The file has only resistances: use :ref:`cli-ert`. Or name the column: ``--columns "M=chargeability"``.
   * - Many doubtful polarizations
     - IP is weaker than the resistivity, so it is noisier. Give a larger ``--ip-error``.

.. seealso::

   :ref:`guide-ip` explains the method, and :ref:`guide-ip-clay` how to tell clay from salt water.
