.. _field-files:

Reading of your own files
=========================

Every ``fit`` reads files by itself, so most studies never call a reading function.
This page is for the day when a file does not read as expected.

Tables
------

CSV and Excel files need one row for each measurement. The columns can have the names
that are usual in the field, in English or in French. WATex renames them and writes
what it did:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame({"pk": [0, 10, 20], "rho": [120, 80, 95]})
   >>> profile = wx.read_erp(field)
   >>> profile
      station  resistivity
   0      0.0        120.0
   1     10.0         80.0
   2     20.0         95.0
   >>> profile.attrs["log"]
   ["Column 'rho' was read as 'resistivity'.", "Column 'pk' was read as 'station'."]

Instead of ``field``, write ``"line1.csv"`` or ``"lines.xlsx"``, with ``sheet="L1"``
for one sheet. If a name is not recognized, the error lists the columns of the file.
Say then which one is which:

.. code-block:: pycon

   >>> field = pd.DataFrame({"no": [0, 10, 20], "value": [120, 80, 95]})
   >>> names = {"no": "station", "value": "resistivity"}
   >>> wx.read_erp(field, columns=names)["resistivity"].tolist()
   [120.0, 80.0, 95.0]

``columns`` works in the same way in every ``fit``.

.. list-table:: What each method reads
   :header-rows: 1
   :widths: 24 22 54

   * - Method
     - Function
     - Columns or files
   * - Profile
     - :func:`~watex.read_erp`
     - ``station`` (m) and ``resistivity`` (ohm.m); coordinates if you have them
   * - Several profiles
     - :func:`~watex.read_profiles`
     - The same, with ``line``, and ``site`` for several villages
   * - Map of parallel lines
     - :func:`~watex.read_gradient`
     - ``line``, ``station``, and ``resistivity`` or ``voltage`` and ``current``
   * - Sounding
     - :func:`~watex.read_ves`
     - ``ab2`` and ``mn2`` (m), ``resistivity``
   * - Several soundings
     - :func:`~watex.read_soundings`
     - A column with the name of the ``sounding``, or one column for each of them
   * - ERT and IP
     - :func:`~watex.read_ert`
     - Res2dinv ``.dat``, ``.WDA``, pyGIMLi ``.data`` or ``.ohm``, SimPEG ``.obs``, objects of :ref:`these two <guide-exchange>`, or a table with ``a``, ``b``, ``m``, ``n``
   * - SIP
     - :func:`~watex.read_sip`
     - One file for each frequency, or a table with ``frequency``
   * - SSIP
     - :func:`~watex.read_srs`
     - ``.SRS`` recordings
   * - Self-potential
     - :func:`~watex.read_sp`
     - ``station`` (m) and ``potential`` (mV)
   * - Pumping test
     - :func:`~watex.read_pumping`
     - ``time`` or ``flow``, and ``drawdown`` (m) or the depth of the water
   * - Water analyses
     - :func:`~watex.read_water`
     - One row for each sample: ``Ca``, ``Mg``, ``HCO3``... (mg/L)
   * - Boreholes
     - :func:`~watex.read_boreholes`
     - ``site``, coordinates, ``flow``, depths and water level

Tables of a report
------------------

A table that comes from a report often has a title above the names, names on several lines, a line
with the units, or coordinates in degrees, minutes and seconds. Such files are read as they are:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {
   ...         "Village": ["Ameakro", "Bakarykro"],
   ...         "X": ["003° 22' 58.9\'\'", "003° 12' 10.0\'\'"],
   ...         "Y": ["07° 14' 01.4\'\'", "06° 53' 20.3\'\'"],
   ...         "AE (m)": ["66 - 75", "58"],
   ...         "Q (m3/h)": [5, 4],
   ...     }
   ... )
   >>> table = wx.read_boreholes(field, west=True)
   >>> table.round(3)
           site  longitude  latitude  flow  inflow_top  inflow_bottom
   0    Ameakro     -3.383     7.234     5        66.0           75.0
   1  Bakarykro     -3.203     6.889     4        58.0           58.0

``west=True`` says that the longitudes are west of Greenwich, which this table forgets. Without it,
WATex warns you, because the map would be reversed.

Soundings with AB and not AB/2
------------------------------

The tables of WATex hold half distances. If your file has the whole ones, say so, and
they are divided by two:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {"AB": [2, 4, 8], "MN": [0.8, 0.8, 0.8], "rho": [104, 70, 39]}
   ... )
   >>> wx.read_ves(field, columns={"AB": "ab", "MN": "mn"})
      ab2  mn2  resistivity
   0  1.0  0.4        104.0
   1  2.0  0.4         70.0
   2  4.0  0.4         39.0

This mistake is common and gives layers twice too deep, so look at the first line of
the result.

Sections
--------

:func:`~watex.read_ert` returns an :class:`~watex.ElectricalSurvey`, which knows its
electrodes and draws its measurements:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {
   ...         "A": [0, 5, 10],
   ...         "B": [15, 20, 25],
   ...         "M": [5, 10, 15],
   ...         "N": [10, 15, 20],
   ...         "R": [1.1, 1.0, 1.3],
   ...     }
   ... )
   >>> survey = wx.read_ert(field, columns={"R": "resistance"})
   >>> survey
   ElectricalSurvey(3 measurements, 6 electrodes from 0 to 25 m)
   >>> survey.data["resistivity"].round(1).tolist()
   [34.6, 31.4, 40.8]

The positions of the electrodes are in metres along the line. Leave out the column
``B`` when this electrode is very far away (pole-dipole). ``topography`` takes a table
with ``x`` and ``elevation``. Every array along a line is read, and :ref:`arrays` shows
them.

Files with errors
-----------------

An error of WATex says what to do. Here the sounding has a value that no ground can
give:

.. code-block:: pycon

   >>> bad = pd.DataFrame({"ab2": [1, 2, 3], "rho": [104, -70, 39]})
   >>> try:
   ...     wx.read_ves(bad)
   ... except wx.exceptions.WatexError as error:
   ...     print(error)
   `resistivity` has 1 value(s) that are zero or negative. The first one is -70, at row 2.

Nothing is corrected in silence. A repaired value would come back later as a layer
that does not exist.
