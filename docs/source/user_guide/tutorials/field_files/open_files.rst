.. _tutorial-field-files-open:

Opening and checking the files
==============================

Content of a file
-----------------

:func:`~watex.read_syscal` reads the ``.bin`` file of the instrument. It looks at how the electrodes move, and says what the survey is:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> for name in ("L1", "SE1", "G0"):
   ...     field = wx.read_syscal(f"{name}.bin")
   ...     print(name, field.attrs["kind"], len(field))
   L1 profile 21
   SE1 sounding 21
   G0 map 20

.. list-table::
   :header-rows: 1
   :widths: 16 50 34

   * - Kind
     - Movement of the electrodes
     - Next function
   * - ``sounding``
     - The middle stays, and AB grows
     - :func:`~watex.read_ves`
   * - ``profile``
     - All the electrodes move together
     - :func:`~watex.read_erp`
   * - ``map``
     - A and B stay, and M and N move between them
     - :func:`~watex.read_gradient`
   * - ``line``
     - Any other movement, as in ERT
     - :func:`~watex.read_ert`

You can give the ``.bin`` file directly to the function of the last column. If it is not the right one, the message says which one to use.

Wrong readings
--------------

The instrument repeats each measurement and keeps the deviation between the repeats. A dry electrode, a cut cable or a power line makes it grow. Look at the largest ones first:

.. code-block:: pycon

   >>> field = wx.read_syscal("L1.bin")
   >>> columns = ["m", "n", "voltage", "current", "resistivity", "deviation"]
   >>> field.sort_values("deviation", ascending=False)[columns].head(3)
           m      n    voltage  current  resistivity  deviation
   3   120.0  140.0   -0.41000   157.66     4.044058      38.00
   18  270.0  290.0  101.46152   269.46   585.547500       0.89
   5   140.0  160.0  104.54420   269.52   603.203740       0.86

The first row has a deviation of 38 percent and a negative voltage, while all the others are positive. The instrument writes a positive resistivity even so, and 4 ohm.m looks like very good news. WATex
warns about both signs when it reads the file, and keeps the messages:

.. code-block:: pycon

   >>> for note in field.attrs["log"]:
   ...     print(note)
   1 reading(s) have a voltage of the wrong sign, so their resistivity is not reliable: row(s) 3.
   1 reading(s) have repeats that differ by more than 5 %: row(s) 3. Remove them with `max_deviation` of read_syscal.

Remove it with a limit on the deviation:

.. code-block:: pycon

   >>> clean = wx.read_syscal("L1.bin", max_deviation=5)
   >>> len(field), len(clean)
   (21, 20)

A limit of 5 percent is usual. If it removes many readings, the contact of the electrodes was poor: add water to them and measure again, rather than raise the limit.

Text files of Prosys
--------------------

If Prosys already exported your ``.bin`` files as text, the same functions read these texts, both with tabs and with spaces. The binary file is better when you have the choice, because it also
keeps the date, the number of repeats and the contact resistance of each reading.

.. note::

   The ``.bin`` files known today come from the Syscal Pro. If WATex refuses the file of another instrument, export it as text with Prosys. The maps of Geosoft (``.gdb``, ``.grd``, ``.map``) are not read: export
   them as CSV.
