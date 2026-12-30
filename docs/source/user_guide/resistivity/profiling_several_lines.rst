.. _guide-profiling-several-lines:

ERP: Shapes on a map of lines
=============================

One profile gives one letter, and the noise can change it. When eight lines give the same letter at the
same place, it is hard to doubt. Three maps show this, and each one answers another question:

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Map
     - Question
     - What it does not say
   * - Iso-resistivity
     - Where is the ground conductive?
     - The colors between two lines are only drawn
   * - Profiles at their places
     - Is this low on every line, and on both sides?
     - Weak lows are hard to see
   * - Shapes and types
     - What kind of limit continues from line to line?
     - How conductive the zone is

The survey
----------

Eight lines, 40 m apart, cross a wide conductive zone and a contact with another rock. A small pocket of
clay is on one line only:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> random = np.random.default_rng(0)
   >>> line, station = np.meshgrid(np.arange(0, 281, 40), np.arange(0, 501, 10))
   >>> line, station = line.ravel(), station.ravel()
   >>> zone = 1 / (1 + ((station - 130 - 0.2 * line) / 40) ** 6)
   >>> contact = 1 / (1 + np.exp(-(station - 330 - 0.2 * line) / 8))
   >>> pocket = 1.2 * np.exp(-(((station - 240) / 15) ** 2)) * (line == 40)
   >>> rho = 900 * np.exp(-1.2 * zone - 1.6 * contact - pocket)
   >>> noise = np.exp(random.normal(0, 0.05, line.size))
   >>> survey = pd.DataFrame({"line": line, "station": station, "resistivity": rho * noise})
   >>> model = wx.ResistivityMap().fit(survey)

Iso-resistivity map and profiles
--------------------------------

``isolines=True`` draws lines of equal resistivity at round values. A number says about how many you
want, and a list gives the values:

.. code-block:: pycon

   >>> ax = model.plot(isolines=True, cmap="jet")
   >>> ax = model.plot(isolines=[300, 500, 800])
   >>> ax = model.plot(kind="profiles")

.. figure:: /images/user_guide/profiling_isolines_and_profiles.png
   :alt: A map with lines of equal resistivity, and the same survey as eight curves side by side.
   :align: center
   :width: 100%

   The same survey twice. At the right, the blue parts are under the usual resistivity of the site.

The profiles show the readings themselves, and nothing between two lines. They stand on the map like
the sections of a fence, but flat, so no curve hides another one. A profile has only one depth: standing
it up in 3D would not show more.

:func:`~watex.plot_profiles` draws them without the axes. It also works for two lines, or for lines
that are not parallel, when the stations have coordinates:

.. code-block:: pycon

   >>> ax = wx.plot_profiles(survey, compare="line", fill="both")

``compare="line"`` takes the usual value of each line instead of the one of the site. Use it to see the
lows of a line that is resistive everywhere.

Map of the shapes
-----------------

WATex reads the :ref:`shape and the type <guide-profiling-shapes>` of every anomaly of every line, and
joins those that follow each other:

.. code-block:: pycon

   >>> ax = model.plot(kind="shapes")
   >>> ax = model.plot(kind="types")

.. figure:: /images/user_guide/profiling_shapes_map.png
   :alt: Two maps of eight lines. A row of H letters and a row of C and K letters cross all of them.
   :align: center
   :width: 100%

   The letters of the survey. Full letters continue on the next lines, and white ones are alone.

The zone of ``U`` and ``H`` and the contact cross all the lines. The pocket stays alone, so it is not a
place to start with. The types say ``CB2P`` for the zone too, because the type looks at the whole line and
the contact is on every line. Read the shapes first.

The letters are put in families, because the noise changes a ``C`` into a ``K`` more easily than into a
``V``:

.. list-table::
   :header-rows: 1
   :widths: 20 16 64

   * - Family
     - Shapes
     - When it continues over many lines
   * - Narrow low
     - ``V``, ``W``
     - A fracture zone, and its direction
   * - Wide low
     - ``U``, ``H``
     - A thick weathering, a wide broken zone or a valley with clay
   * - Contact
     - ``C``, ``K``
     - The limit between two rocks. The letter is on the step, not on the lowest station
   * - Broken high
     - ``M``
     - A resistive body, broken in its middle
   * - End of line
     - any step near an end
     - Unknown: measure a longer line

``shapes_`` has one row for each group:

.. code-block:: pycon

   >>> columns = ["family", "n_lines", "agreement", "shape", "type", "chance"]
   >>> model.shapes_[columns].round(2)
            family  n_lines  agreement shape  type  chance
   group
   0       contact        8        1.0     C  CB2P     0.0
   1      wide low        8        1.0     U  CB2P     0.0

``agreement`` is the part of the lines with this family. ``chance`` is the part of random maps, where each
line slides along itself, in which as many lines follow each other. The pocket is in ``anomalies_``, with
the group -1: nothing continues it.

Your own files
--------------

:func:`~watex.io.read_erp` reads one file for each line. Give each line its distance from the first one, in
metres, and put them together:

.. code-block:: python

   files = {0: "line_1.csv", 50: "line_2.csv", 100: "line_3.csv"}
   survey = pd.concat(
       [wx.io.read_erp(file).assign(line=distance) for distance, file in files.items()],
       ignore_index=True,
   )

- ``line`` is a distance and not a name, because WATex uses it to know which line is the next one.
- The lines must be parallel, with their station 0 on the same side. If one was walked the other way,
  replace its stations by the length of the line minus the station.
- With ``easting`` and ``northing``, or ``longitude`` and ``latitude``, the maps are drawn at their true places.
- The shapes need three lines, and five stations on each. The profiles at their places need two lines.

One table with a column for the line also works, in Excel too: ``wx.ResistivityMap().fit("survey.xlsx")``.

Read and change the result
--------------------------

``anomalies_`` has every anomaly of every line. Here is the contact, line by line:

.. code-block:: pycon

   >>> contact = model.anomalies_[model.anomalies_["group"] == 0]
   >>> contact[["line", "place", "shape", "type"]].head(3)
      line       place shape  type
   0   0.0  330.416060     C  CB2P
   2  40.0  337.068595     C  CB2P
   5  80.0  346.241351     C    CP

Save the two tables with ``model.anomalies_.to_csv("anomalies.csv")`` and ``model.shapes_.to_csv("shapes.csv")``.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - When to change it
   * - ``min_lines=3``
     - Raise it to 4 or 5 when you have many lines, to keep only what is long
   * - ``reach=1.0``
     - Lower it when lines are far apart, if letters that have nothing in common are joined. Raise it for a
       zone that crosses the lines at a low angle
   * - ``max_chance=0.2``, in ``plot``
     - A group with a larger chance has a dashed line. Lower it to be stricter

In :ref:`SBC <app-map>`, the same maps are drawn without writing code.

What to expect from it
----------------------

We computed the profiles of 40 simulated sites, with eight lines each, AB = 180 m and 5 percent of noise. 40
other sites had only noise and small changes of the ground:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Ground
     - A sure group of shapes
     - A sure conductive axis
   * - Zone 120 m wide
     - 10 of 10 sites, ``H``
     - 10 of 10
   * - Contact, 3000 and 400 ohm.m
     - 10 of 10 sites, ``C`` or ``K``
     - 4 of 10, not on the contact
   * - Pocket of clay on two lines
     - 0 of 10, as it should
     - 0 of 10
   * - Fracture 12 to 24 m wide, under 15 m of weathered ground
     - 2 of 10
     - 3 of 10
   * - Nothing
     - 4 of 40, false
     - 9 of 40, false

- The shapes find **contacts**, and the axes do not, because a contact has no low to follow. The edge of
  a rock is often broken, so it is a place to check with a :ref:`sounding <guide-sounding>`.
- A contact was found within about 30 m of its true place. It needs a conductive side under the median of
  its line: if the contact is at the very beginning or the end, lengthen the lines.
- A **thin fracture under a thick cover** is nearly invisible on a profile, whatever the map. Use a
  :ref:`line of electrodes <guide-ert>`.
- A sure group is not a proof of water. Its shape says how the ground changes, not what fills it.

If the readings are very irregular, few anomalies are kept: each one must fall by 20 percent, and by
four times the noise between two stations.

.. code-dropdown:: /../scripts/generate_user_guide_profiling_several_lines.py
   :language: python
   :title: View the script of the figures on this page
