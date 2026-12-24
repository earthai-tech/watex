.. _app-measurements:

Table of measurements
=====================

A good inversion begins with good data. The tab ``Measurements`` shows what the file holds, one row
for each measurement, and lets you leave out what is wrong.

.. figure:: /images/app/measurements_table.png
   :alt: The measurements of a line, with two rows that are not ticked.
   :align: center
   :width: 100%
   :figclass: wx-window

   The measurements of a line. Rows 4 and 5 are left out.

Leave out a measurement
-----------------------

Untick **Use**. The row stays in the table and in the project, but the inversion and the figure
ignore it. On a sounding, the point becomes gray.

.. figure:: /images/app/sounding_point_left_out.png
   :alt: A sounding with one gray point, and its row without a tick.
   :align: center
   :width: 85%
   :figclass: wx-window

   The point at AB/2 = 100 m is left out. It is gray on the curve, and the layers no longer depend on it after a new inversion.

``Line > Errors of the measurements`` finds the rows that the section does not explain: see :ref:`app-line-checks`.

For many rows, select them and press ``Do not use the selected rows``. ``Use them`` takes them back.
To choose points on the figure with the mouse, open :ref:`app-processing`.

Every change here can be taken back with **Undo**, also after you save the project and open it another
day.

Which ones should you leave out?

- A resistivity far from its neighbors, above and below on a line, or before and after on a
  sounding.
- After an inversion, a row with a low **Weight**: the inversion found that it does not agree with
  the others, and already gives it less importance.
- All the rows of an electrode with a bad contact. The step *Bad electrodes* finds it: see :ref:`app-noisy-line`.

.. warning::

   A point that is different can also be the target. Leave it out for a reason that you know from
   the field, not to make the RMS smaller.

Change the values
-----------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Item
     - You can write in
     - Added after the calculation
   * - Sounding
     - AB/2, MN/2, resistivity
     - Calculated value, difference in percent
   * - Profile
     - Station, resistivity
     -
   * - Line
     - ERT and IP: resistance, resistivity, chargeability, phase, error. SIP and SSIP: only *Use*
     - Calculated value, weight, calculated phase

``Add a row`` and ``Delete the selected rows`` are there for soundings and profiles. The columns in
gray cannot be changed. When the resistivity of a line changes, its resistance follows. The file of
the field never changes: the project keeps the first values and your corrections.

After a change, the result of a profile or of a line disappears, because it was for other data. Press
**Invert** again. The layers of a sounding stay, and you see at once how they agree with the new
values.

Write a sounding in the field
-----------------------------

``File > New sounding`` opens a table with usual values of AB/2, from 1 to 100 m. Write the
resistivities during the measurement: the curve grows with each one, and a wrong reading is seen
while the electrodes are still in the ground.
