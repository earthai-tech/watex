.. _app-sounding:

Soundings (VES)
===============

How deep is the rock under this point? A sounding answers with a few layers, each with a resistivity
and a thickness. The curve that you measured is on the left, and the layers are on the right.

1. Open the sounding
--------------------

Open a table with AB/2 and the apparent resistivity, and MN/2 if you have it. A file can hold several
soundings, with a column for their names. ``File > New sounding`` opens an empty table.

.. figure:: /images/app/sounding_measured.png
   :alt: The measured curve of a sounding, without layers yet.
   :align: center
   :width: 80%
   :figclass: wx-window

   Boundiali SE1 before the inversion.

Look at the curve before anything else. It goes down, then up: a conductive layer lies between two
that are more resistive, so three layers are the least that you need. A point far from the curve is
often a reading error.

2. Choose the settings
----------------------

- **Array**: Schlumberger or Wenner.
- **Layers**: from 1 to 8. Begin with the number that the shape of the curve suggests.
- **Error of the data**: 5% is usual.

``Position`` and ``Elevation`` are only for a :ref:`section between soundings <app-section>`.

3. Invert
---------

Press **Invert**, or F6 for all the soundings of the project.

.. figure:: /images/app/sounding_and_layers.png
   :alt: The calculated curve on the measurements, and the three layers.
   :align: center
   :width: 100%
   :figclass: wx-window

   Three layers explain Boundiali SE1 with an RMS of 2.9%.

The orange curve must pass through the points. Here it does, and the rock begins at 46.5 m, under a
conductive layer of 34 ohm.m. The curve can be in several parts, one for each MN: a small
step between them is normal, and the inversion takes it into account.

If the curve misses several points in the same way, add a layer. If it already passes through all
of them, one more layer adds nothing that you can trust.

4. Check before you drill
-------------------------

- The 95% intervals in the :ref:`table of the layers <app-layers>` say how well each number is known.
- **Equivalent** shows other layers that explain the same curve.
- ``View > Logarithmic AB/2 and depth`` shows the thin layers near the surface better.

A sounding supposes flat layers under the whole length of AB. Near a fault or a slope, prefer a
:ref:`line of electrodes <app-ert>`. The chapter :ref:`guide-sounding` explains the method and does the
same in Python.
