.. _cli-ip:

watex ip: polarization section
==============================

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

The results are those of :ref:`watex ert <cli-ert>`, with two more:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``ip_misfit``
     - Difference between the measured and the calculated polarization, in mV/V or in mrad
   * - ``n_ip_doubtful``
     - Number of polarizations that do not fit the others

What the command does
---------------------

1. It finds the section of the resistivity, as :ref:`watex ert <cli-ert>` does.
2. It keeps this section, and finds the polarization of each block that explains the measured ones.
3. It gives less weight to the polarizations that do not fit the others. ``n_ip_doubtful`` counts them.
4. It divides the polarization by the resistivity, for the ``normalized`` view.

An error in the resistivity goes into the polarization. Check the first section before you read the second one.

The file
--------

The same as for :ref:`watex ert <cli-ert>`, with a ``chargeability`` (mV/V) or a ``phase`` (mrad) for each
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

Clay, salt water or metal
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Resistivity
     - Polarization
     - Often
   * - Low
     - High
     - Clay. It holds water, but does not give it.
   * - Low
     - Low
     - Salt water, or a rock full of fresh water
   * - High
     - Low
     - Dry or fresh rock
   * - Any
     - Very high
     - Metallic minerals, such as pyrite, or graphite

For a borehole, the conductor with a low polarization is the better target. A sample of the ground, or a borehole nearby, is
still needed to be sure.

Error of the polarization
-------------------------

``--ip-error`` is in the unit of the file, not in %. The default is a tenth of the middle value. A larger one gives a
smoother section and accepts noisier data:

.. code-block:: console

   $ watex ip line.csv --ip-error 5 --view ip --figure careful.png
   Induced polarization
     misfit         3.071 %
     abs_error      3.615 %
     ip_misfit      4.723
     n_data         378
     n_doubtful     20
     n_ip_doubtful  7
     n_iter         8
   Written: careful.png

.. figure:: /images/cli/ip_careful.png
   :alt: Chargeability section with a larger error.
   :align: center
   :width: 100%

   With an error of 5 mV/V, the clay stays visible, but smoother.

The ``ip_misfit`` rises from 0.54 to about 5 mV/V, because the command stops earlier. If your readings repeat within
5 mV/V in the field, this is the right section to show, not the sharper one.

The table of blocks
-------------------

``--table`` has the columns of :ref:`watex ert <cli-ert>`, with ``chargeability`` or ``phase``, and ``normalized``.

Options
-------

.. cli-options:: ip

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ip = wx.IP(ip_error=0.5)
   ip.fit("line.csv")
   print(ip.summary())
   ip.plot(["section", "ip"])
   ip.section_           # the table of blocks

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``This survey has no chargeability and no phase``
     - The file has only resistances: use :ref:`watex ert <cli-ert>`. Or name the column: ``--columns "M=chargeability"``.
   * - Many doubtful polarizations
     - IP is weaker than the resistivity, so it is noisier. Give a larger ``--ip-error``.

.. seealso::

   :ref:`guide-ip` explains the method, and :ref:`guide-ip-clay` how to tell clay from salt water.
