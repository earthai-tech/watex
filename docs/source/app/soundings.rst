.. _app-soundings:

Soundings and profiles
======================

How deep is the rock, and where on the line should you drill? A sounding answers the first
question, a profile the second.

Layers of a sounding
--------------------

Open a table with AB/2 and the apparent resistivity, and MN/2 if you have it. ``File > New
sounding`` opens an empty table, to write the values in the field. Choose the array and the
number of layers, then press **Invert**.

.. figure:: /images/app/sounding_and_layers.png
   :alt: The measured and calculated curve of a sounding, and its three layers.
   :align: center
   :width: 100%
   :figclass: wx-window

   Boundiali SE1 with three layers. The orange curve passes through the measurements, with an RMS
   of 2.9%.

The table at the bottom right gives the resistivity, the thickness and the depth of each layer,
with their 95% intervals. Here the rock begins at 46.5 m.

You can also change the layers yourself, and the curve follows:

- drag a vertical side to change a resistivity, or a horizontal side to change a depth;
- click with the right button to split or delete a layer;
- write a value in the table;
- press **Undo** to go back.

Other layers with the same curve
--------------------------------

Several grounds can give the same curve. Press **Equivalent** to see them.

.. figure:: /images/app/sounding_equivalent_layers.png
   :alt: Dashed lines show other layers that explain the sounding almost as well.
   :align: center
   :width: 100%
   :figclass: wx-window

   Thirty other models of Boundiali SE1, in green.

All of them put the rock between 44 and 51 m, so its depth is reliable. Its resistivity goes from
700 to 10 000 ohm.m, so the sounding does not say it. A borehole nearby, or a longer AB, would.
The chapter :ref:`guide-sounding` explains why.

Section between soundings
-------------------------

Give each sounding its position on the line, invert them all with F6, then press **Section**.

.. figure:: /images/app/section_between_soundings.png
   :alt: The apparent resistivity between four soundings, above their layers.
   :align: center
   :width: 100%
   :figclass: wx-window

   The four soundings of Boundiali: what was measured above, and the layers below.

Without positions, SBC puts the soundings at equal distances and says so in the title. With an
elevation for each one, the layers are drawn at their true height.

.. _app-profiles:

Drilling station of a profile
-----------------------------

Open a table with the stations and their apparent resistivity, then press **Find the station**.

.. figure:: /images/app/profile_and_station.png
   :alt: A resistivity profile, its anomaly in blue and the drilling station.
   :align: center
   :width: 100%
   :figclass: wx-window

   Line 3 of Gbalo. The blue band is the anomaly, and the triangle is the station.

If people cannot drill at some places, write them in **No drilling at**, with the reason: ``120
waste site; 250 road``. SBC then looks for the best station that is far enough from them. A low
resistivity can be water, and also clay: check the station with a sounding or a line. The chapter
:ref:`guide-profiling` explains the shape, the type and the index of the result.

.. code-dropdown:: /../scripts/generate_app_figures.py
   :language: python
   :title: View the script of the figures of this section
