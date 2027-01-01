.. _guide-station-files:

Water stations: Read and check
==============================

The file of a station is never clean. Messages come twice or not at all, a clock starts again in 1970 after a power cut, and a probe that does not answer writes -127.
:func:`~watex.io.read_station` corrects what is certain, and says it:

.. code-block:: pycon

   >>> import watex as wx
   >>> station = wx.simulate_station()
   >>> table = wx.read_station(station.records)
   >>> print(*table.attrs["log"], sep="\n")
   1 message(s) come from a clock that started again, and were removed. Their true date is not known.
   4 value(s) such as -127 mean that a probe did not answer (temperature), and are missing.
   20 message(s) came more than once, and were joined.
   >>> print(len(station.records), len(table), round(table.attrs["received"]["station"], 3))
   8536 8515 0.986

``received`` is the part of the expected messages that arrived. WATex finds the time between two messages in the file, here 15 minutes. Give ``every="15min"`` when many are lost.

Which files
-----------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - What you have
     - Example
   * - CSV or Excel
     - One column for each probe, such as ``Turbidité (NTU)`` or ``EC (mS/cm)``
   * - JSON
     - A list of messages, or one message on each line
   * - A long table
     - Columns ``date``, ``quantity``, ``value``, as many servers export
   * - Python
     - A DataFrame, or a list of ``dict`` from your own server

.. code-block:: pycon

   >>> messages = [
   ...     {"time": 1767225600, "turbidity": 12.4, "ph": 7.1, "temp": 26.3},
   ...     {"time": 1767226500, "turbidity": 12.9, "ph": 7.1, "temp": -127},
   ... ]
   >>> print(wx.read_station(messages).to_string())
                    date  turbidity   ph  temperature
   0 2026-01-01 00:00:00       12.4  7.1         26.3
   1 2026-01-01 00:15:00       12.9  7.1          NaN

A number of seconds or of milliseconds is a date too. The units in the names of the columns are converted. With several stations in one file, the column ``site`` has their names.

Broken probes
-------------

:class:`~watex.SensorCheck`, written for :ref:`treatment plants <guide-plant-sensors>`, reads a station too:

.. code-block:: pycon

   >>> check = wx.SensorCheck(limits={"turbidity": (0, 3000)}).fit(table)
   >>> names = ["quantity", "problem", "start", "values", "detail"]
   >>> print(check.problems_[names].to_string())
          quantity problem               start  values             detail
   0  conductivity   stuck 2026-07-11 08:45:00      94  135 for 94 values

The conductivity stayed on one value for a day. ``clean_`` is the table without these values. With several stations, choose one with ``site``.

A probe that gets dirty slowly is not broken, and this check does not see it without hand samples. This is the work of the :ref:`next page <guide-probe-correction>`.

Limits
------

- A message of a clock that started again is removed, because nobody knows its date. A board with a clock that keeps the time avoids this loss.
- A lost message stays missing. WATex never fills it.
