.. _app-settings:

Settings panel
==============

What does each setting change, and when should you move it? The panel on the right holds the
settings of the open item. This page explains all of them, with the texts of the **?** in the
application.

.. figure:: /images/app/settings_of_a_line.png
   :alt: The settings of a line, from the topography to the sections to show.
   :align: center
   :width: 48%
   :figclass: wx-window

   The settings of a line.

From top to bottom, a line has four parts: its topography, the settings of the inversion, the
button **Invert**, and the sections to show. A sounding has the :ref:`table of its layers
<app-layers>` at the bottom, and a profile the numbers of its station.

How it works
------------

- The usual values are good for a first inversion. Change one setting at a time, and compare.
- A setting of the inversion does nothing before you press **Invert** again. The array and
  *Sections to show* change the figure at once.
- An empty box means the automatic value, which is written in gray.
- Write a decimal with a point or a comma. If a value is not possible, SBC says so and puts the last
  one back.
- The settings are saved in the project, separately for each item.

Soundings
---------

.. sbc-settings:: Soundings

Profiles
--------

.. sbc-settings:: Profiles

ERT, IP, SIP and SSIP lines
---------------------------

.. sbc-settings:: Lines of electrodes

SSIP recordings
---------------

.. sbc-settings:: Recordings (SSIP)

Topography
----------

.. sbc-settings:: Topography
