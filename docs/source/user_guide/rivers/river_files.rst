.. _guide-river-files:

River files and units
=====================

:func:`~watex.read_river` reads the table of a station from a CSV, text or Excel file. All the methods for rivers call it for you, so you can give them the file directly. Read the file yourself first when
its columns, units or dates are unusual, to see what WATex understood.

Columns
-------

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Column
     - Unit
     - Names that are found
   * - ``date``
     - 
     - ``Date``, with or without the hour
   * - ``flow``
     - m³/s
     - ``Flow``, ``Discharge``, ``Débit``, ``Q``
   * - ``concentration``
     - mg/L
     - ``Concentration``, ``SSC``, ``TSS``, ``MES``
   * - ``turbidity``
     - NTU
     - ``Turbidity``, ``Turbidité``
   * - ``rain``
     - mm
     - ``Rain``, ``Rainfall``, ``Pluie``
   * - ``site``
     - 
     - ``Station``, ``Site``, when the file has several stations

The other columns with numbers keep their name, and can help to :ref:`complete the gaps <guide-missing-river-data>`.

File with several stations
--------------------------

This file has two stations, French names, a comma in the decimals, L/s and g/L:

.. code-block:: pycon

   >>> import watex as wx
   >>> text = """Station;Date;Débit (L/s);MES (g/L)
   ... Upstream;13/06/2024 08:00;420000;0,031
   ... Upstream;13/06/2024 09:00;435000;0,038
   ... Upstream;13/06/2024 10:00;;0,040
   ... Downstream;13/06/2024 08:00;610000;0,055
   ... """
   >>> with open("stations.csv", "w", encoding="utf-8") as file:
   ...     size = file.write(text)
   >>> river = wx.read_river(
   ...     "stations.csv",
   ...     site="Upstream",
   ...     flow_unit="L/s",
   ...     concentration_unit="g/L",
   ... )
   >>> river
                    date   flow  concentration
   0 2024-06-13 08:00:00  420.0           31.0
   1 2024-06-13 09:00:00  435.0           38.0
   2 2024-06-13 10:00:00    NaN           40.0

.. important::

   Give the units yourself. WATex does not read them from the names of the columns, so without ``flow_unit`` this river would have 420,000 m³/s.

Without ``site``, WATex stops and gives the names of the stations, because two stations in one series would give a false load.

Decisions of WATex
------------------

.. code-block:: pycon

   >>> for line in river.attrs["log"][-2:]:
   ...     print(line)
   Only the station 'Upstream' was read.
   Dates such as '13/06/2024 08:00' were read with the day first. Change it with `day_first`.

Read this list once for each new file. The order of the day and the month is the most dangerous error: 06/04/2011 can be April or June, and the file still looks right. If no date settles it, give ``day_first``.

Gaps
----

- An empty cell is a missing value. A zero is a measurement: never write 0 for a sensor that was stopped.
- A date that is not in the file is a gap too. You do not need to add an empty row.
- A date that appears twice takes the mean of its values.
- Rows without a date are removed, and the others are sorted.

Columns with other names
------------------------

Give your names with ``columns``:

.. code-block:: pycon

   >>> import pandas as pd
   >>> table = pd.DataFrame(
   ...     {"when": ["2024-06-13", "2024-06-14"], "gauge_7": [12.0, 15.0]}
   ... )
   >>> wx.read_river(table, columns={"when": "date", "gauge_7": "flow"})
           date  flow
   0 2024-06-13  12.0
   1 2024-06-14  15.0

Other files of a river
----------------------

- **Samples for the turbidity curve:** one row for each bottle, with its turbidity and its concentration. See :ref:`guide-suspended-matter`.
- **Analyses of the particles:** :func:`~watex.read_contaminants` reads the file of the laboratory. See :ref:`guide-river-contaminants`.
