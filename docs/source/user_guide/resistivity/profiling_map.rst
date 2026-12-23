.. _guide-profiling-map:

ERP: Map of parallel lines
==========================

One profile shows where a fracture zone crosses a line. Several parallel lines show its direction,
and a low that belongs to one line only is easier to doubt. The rectangle gradient array measures
such a map quickly: A and B stay far away, and only M and N move.

Reading of the file
-------------------

:func:`~watex.read_gradient` needs one row for each station, with the line, the station, and either
the resistivity or the voltage and the current. Names such as ``Profils``, ``Vp``, ``I``, ``Chg``
and ``ResCalc`` are found.

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> field = pd.DataFrame(
   ...     {
   ...         "Profils": [0, 0, 100, 100],
   ...         "Stations": [-10, 10, -10, 10],
   ...         "Vp": [12.0, 8.0, 9.5, 7.0],
   ...         "I": [0.5, 0.5, 0.5, 0.5],
   ...         "Chg": [3.1, 5.2, 3.4, 4.9],
   ...     }
   ... )
   >>> survey = wx.read_gradient(field, ab=2000, mn=20)
   >>> survey[["line", "station", "resistivity", "chargeability"]].round()
      line  station  resistivity  chargeability
   0     0    -10.0       3768.0            3.0
   1     0     10.0       2512.0            5.0
   2   100    -10.0       3028.0            3.0
   3   100     10.0       2231.0            5.0

Here ``field`` is made by hand. Write ``"map.csv"`` or ``"map.xlsx"`` for your own file.

Voltages are in mV and currents in A, as most instruments write them. ``voltage_unit`` and
``current_unit`` change this.

Geometric factor
----------------

For M and N at the distances :math:`AM`, :math:`BM`, :math:`AN` and :math:`BN` of the current
electrodes, the apparent resistivity is

.. math::

   \rho_a = K \frac{\Delta V}{I}, \qquad
   K = \frac{2 \pi}{\dfrac{1}{AM} - \dfrac{1}{BM} - \dfrac{1}{AN} + \dfrac{1}{BN}} .

The factor changes from one station to the next, and depends strongly on AB:

.. code-block:: pycon

   >>> from watex.survey import gradient_factor
   >>> gradient_factor([0, 300], ab=2000, mn=20).round().tolist()
   [157064.0, 119375.0]
   >>> gradient_factor([0, 300], ab=3000, mn=20).round().tolist()
   [353414.0, 313337.0]

A wrong AB gives a map with the right shapes and the wrong values. If the file already has a
resistivity, give ``ab`` and ``mn`` anyway: the log says how much the two differ.

.. code-block:: pycon

   >>> field["ResCalc"] = survey["resistivity"]
   >>> again = wx.read_gradient(field, ab=3000, mn=20)
   >>> again.attrs["log"][-1]
   'The resistivity was computed again. It is 2.25 times the one of the file, in the median.'

Drawing of the map
------------------

``surface=True`` fills the ground between the lines. The table needs ``easting`` and ``northing``,
or ``longitude`` and ``latitude``:

.. code-block:: python

   survey = wx.read_gradient("map.csv")
   wx.plot_map(survey, color="resistivity", log=True, surface=True)
   wx.plot_map(survey, color="chargeability", surface=True)

.. figure:: /images/user_guide/profiling_parallel_lines.png
   :alt: Two maps of eleven lines. A conductive band crosses all of them, and a round zone polarizes.
   :align: center
   :width: 100%

   A simulated zone. The band is a fracture zone with water, and the round body in the north is clay.

Both bodies conduct well. The band polarizes a little, and the clay polarizes a lot: this is why the
chargeability is worth its time. A long band that crosses several lines is also a better target than
one isolated low.

The colors between two lines are only drawn. With lines every 100 m, a body of 50 m can lie between
them and stay unseen. The steps along the band come from this too. Places far from any station stay
empty.

Station to drill
----------------

:func:`~watex.read_profiles` gives each line of the file to
:class:`~watex.ResistivityProfiling`:

.. code-block:: python

   for name, line in wx.read_profiles("map.csv").items():
       print(name, wx.ResistivityProfiling().fit(line).station_)

It also reads a file with the profiles of several villages. If there is a column for the village,
its name is added to the name of the line. For one line, use ``wx.read_erp("map.csv", line=100)``.

A gradient map sees down to one depth that is not well known. Before you drill, make a
:ref:`sounding <guide-sounding>` or a :ref:`line of electrodes <guide-ert>` on the best place.

Repeated stations
-----------------

A row that was written twice is removed. If a station has two *different* readings, the first one is
kept and a warning names it, because only the field book can say which one is right.

Negative voltages happen when M and N are exchanged, and also when the signal is weak. With ``ab``
and ``mn``, their size is used and the log counts them. If they are many, look at the raw signals
before you trust the map.

.. code-dropdown:: /../scripts/generate_user_guide_profiling_map.py
   :language: python
   :title: View the script of the figure on this page
