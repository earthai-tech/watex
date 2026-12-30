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
   [157064.0, 119317.0]
   >>> gradient_factor([0, 300], ab=3000, mn=20).round().tolist()
   [353413.0, 313175.0]

A wrong AB changes the values, and it can also draw zones that do not exist. At 490 m from the middle,
the factor is 0.47 times that of the middle with AB = 2000 m, but 0.72 times with 3000 m. If AB is
taken too short, the resistivity falls at both ends of every line, and an axis seems to follow
them. The voltage shows it: over an even ground, it must grow towards the ends as the factor falls. The
log says when it does not.

If the file already has a resistivity, give ``ab`` and ``mn`` anyway: the log says how much the two
differ.

.. code-block:: pycon

   >>> field["ResCalc"] = survey["resistivity"]
   >>> again = wx.read_gradient(field, ab=3000, mn=20)
   >>> again.attrs["log"][-1]
   'The resistivity was computed again. It is 2.24 times the one of the file, in the median.'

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

Add ``isolines=True`` for the lines of equal resistivity, as on an iso-resistivity map. The
:ref:`profiles at their places and the map of the shapes <guide-profiling-several-lines>` complete it.

The colors between two lines are only drawn. With lines every 100 m, a body of 50 m can lie between
them and stay unseen. The steps along the band come from this too. Places far from any station stay
empty.

Axes of the map
---------------

A fracture zone continues from one line to the next. :class:`~watex.ResistivityMap` finds the lows of
each line and joins those that follow each other. The survey of the figure can be simulated in a few
lines:

.. code-block:: pycon

   >>> import numpy as np
   >>> random = np.random.default_rng(0)
   >>> line, station = np.meshgrid(np.arange(-500, 501, 100), np.arange(-490, 491, 20))
   >>> line, station = line.ravel(), station.ravel()
   >>> band = np.exp(-(((0.8 * station + 0.6 * line - 60) / 45) ** 2))
   >>> clay = np.exp(-(((station + 260) ** 2 + (line - 250) ** 2) / 110**2))
   >>> noise = np.exp(random.normal(0, 0.05, (2, line.size)))
   >>> survey = pd.DataFrame(
   ...     {
   ...         "line": line,
   ...         "station": station,
   ...         "resistivity": 4000 / (1 + 5 * band + 9 * clay) * noise[0],
   ...         "chargeability": (3 + 2 * band + 9 * clay) * noise[1],
   ...         "easting": 460000 + 0.77 * line + 0.64 * station,
   ...         "northing": 790000 + 0.64 * line - 0.77 * station,
   ...     }
   ... )
   >>> model = wx.ResistivityMap().fit(survey)
   >>> columns = ["kind", "n_lines", "contrast", "chance", "length", "direction"]
   >>> model.axes_[columns].head(2).round(2)
            kind  n_lines  contrast  chance  length  direction
   0  conductive        6      3.93    0.01  618.20      14.51
   1  conductive        5      4.11    0.03  440.28      44.56

The columns of the table are:

- ``contrast``: how many times the sides are more resistive than the axis.
- ``chance``: the part of random maps with an axis as strong. In a random map, each line keeps its
  values but slides along itself, so nothing continues from one line to the next.
- ``direction``: from 0 to 180 degrees, clockwise from the north.

With a chance of 0.05 or less, the axis is hard to explain by luck. Above 0.2, treat it as an idea to
check. The chance is about the continuity of the axis, not about water: a valley full of clay is a
very sure axis.

Places to check
---------------

``sites_`` gives one place for each conductive axis:

.. code-block:: pycon

   >>> columns = ["line", "station", "resistivity", "chargeability", "polarization"]
   >>> model.sites_[columns].round(1)
       line  station  resistivity  chargeability polarization
   0 -100.0    150.0        941.2            4.3       medium
   1  500.0   -310.0        962.4            4.3       medium

The second axis goes through the clay. WATex did not take its most conductive point, because the
chargeability is high there. It took a point of the same axis with a medium one.

.. code-block:: pycon

   >>> ax = model.plot()

.. figure:: /images/user_guide/profiling_axes.png
   :alt: Map of eleven lines with two conductive axes and a triangle on each one.
   :align: center
   :width: 75%

   The axes of the simulated survey. The triangles are the places to check first.

A village has places where nobody can drill, such as a cemetery. Name them with their line and their
station, and say how far to stay:

.. code-block:: pycon

   >>> model = wx.ResistivityMap(constraints={(-100, 150): "cemetery"}, buffer=60).fit(survey)
   >>> model.sites_[columns].round(1)
       line  station  resistivity  chargeability polarization
   0 -300.0    290.0        968.3            4.2       medium
   1  500.0   -310.0        962.4            4.3       medium

The options that change the axes most are:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Option
     - Effect
   * - ``smooth``
     - The width of the smoothing, twice the distance between stations by default. Increase it if the
       ground near the surface is very irregular.
   * - ``min_contrast``
     - 1.1 leaves out the changes below 10 percent.
   * - ``reach``
     - How far an axis moves between two lines. Lower it if the axes should be straight.
   * - ``min_lines``
     - The number of lines that an axis must cross, 3 by default.

If an axis stays at the end of the lines, the log says it. The real zone can be wider, so measure
longer lines before you drill. Check AB too, and find the axes again with another value: an axis that
goes away was not in the ground.

One line of the map
-------------------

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
   :title: View the script of the figures on this page
