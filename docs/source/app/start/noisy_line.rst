.. _app-noisy-line:

A line with bad measurements
============================

An electrode in dry sand, a cable that somebody moved, a radio nearby: every field line has wrong measurements.
Which ones are they, and what do they do to the section? This page cleans a line in five steps, from the file to the
result.

:download:`noisy_line.csv </app/data/noisy_line.csv>` is a dipole-dipole line of 48 electrodes, one every 5 m, with
resistance and chargeability. It is simulated, so the end of the page can say which measurements were wrong. Drop it on
the window to follow.

1. Look at the data
-------------------

In ``Sections to show``, tick the measured resistivity and the measured polarization.

.. figure:: /images/app/noisy_measured.png
   :alt: The measured sections, with two diagonals of bad points that start at 120 m and some spots.
   :align: center
   :width: 100%
   :figclass: wx-window

   The measured sections of the line.

The ground changes slowly from one measurement to the next. Two things here do not:

- **two slanted lines of points** that start at 120 m and go down on each side. All the measurements that use one
  electrode are on them;
- **single spots**, far from their neighbors, at 28, 50, 60 and 87 m for example.

The wide colored shape on the right, from 150 to 210 m, is different. It has many points that agree, so it is the ground.

2. Ask for the quality
----------------------

Press **Statistics** (F8).

.. figure:: /images/app/noisy_quality.png
   :alt: The quality is 72 of 100. The lowest bar is that of the suspicious measurements.
   :align: center
   :width: 100%
   :figclass: wx-window

   The quality before any correction. The worst check is on top.

The score is 72 of 100, and SBC says where to begin: 5.1% of the measurements are suspicious. In the list, open ``Quality of each electrode
(figure)``:

.. figure:: /images/app/noisy_electrodes.png
   :alt: One bar for each electrode. The one at 120 m is far above all the others.
   :align: center
   :width: 85%
   :figclass: wx-window

   Difference between the measurements of each electrode and their neighbors.

Two bars are orange, but they are not alike. The bar at 120 m stands alone: this is a bad contact. The one at 165 m has
high neighbors on its right, so something in the ground changes there. Keep it.

3. Correct
----------

Open the tab **Processing**, or press F7. Go from the largest errors to the smallest ones, because a bad electrode also
disturbs the judgement of its neighbors. The usual options are good here:

.. list-table::
   :header-rows: 1
   :widths: 38 16 46

   * - Step
     - Rejected
     - Why
   * - Negative resistivities
     - 3
     - No ground has a negative resistivity
   * - Bad electrodes
     - 71
     - SBC finds the electrode at 120 m, and only this one
   * - Spikes against the neighbours
     - 9
     - The spots of the resistivity
   * - Spikes of the polarization
     - 8
     - The spots of the chargeability

.. figure:: /images/app/noisy_steps.png
   :alt: The line before and after four steps, with crosses on the rejected points, and the table of the steps.
   :align: center
   :width: 100%
   :figclass: wx-window

   After the four steps. The crosses are the rejected measurements, and most of them are on the two slanted lines.

91 measurements of 666 are out, or 14%. This is much, but 71 of them come from one electrode, and the measurements
around them see the same ground.

.. warning::

   Do not work for the score. After the third step it is 92, and after the fourth it is only 68. The data are better than
   before: the noise is lower, so the check of the electrodes now sees the two sides of the conductive body. Its advice says it: *If the ground really changes
   there, keep them.*

4. Invert, then look at the errors
----------------------------------

Close the window and press **Invert**. The RMS is 2.9%. Then open ``Line > Errors of the measurements``:

.. figure:: /images/app/noisy_errors.png
   :alt: Almost all the differences are below 9 percent, and eight are above 13 percent.
   :align: center
   :width: 80%
   :figclass: wx-window

   The differences after the inversion. SBC proposes to leave out four measurements.

Two spikes had passed the third step. One was near the slanted lines, and the other in the deep part. The section
does not explain them: they are 69 and 174% away. Press ``Do not use these 4 measurements``, and **Invert** again.

The two others of the four were good measurements at the side of the clay. To lose them changes nothing here. On a line with
few data, look at each one in the table first.

5. Compare
----------

.. figure:: /images/app/noisy_before_after.png
   :alt: Sections before and after the corrections. False zones disappear around 120 m.
   :align: center
   :width: 100%
   :figclass: wx-window

   Above: the first data, without *Less weight to doubtful data*. Below: the corrected data.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * -
     - Before
     - After
     - True
   * - RMS of the resistivity
     - 20.8%
     - 2.8%
     - 2% of noise
   * - Misfit of the polarization
     - 10.9 mV/V
     - 0.7 mV/V
     -
   * - Surface, from 108 to 122 m
     - 96 ohm.m
     - 150 ohm.m
     - 300 ohm.m
   * - Rock, from 128 to 140 m, 10 to 16 m deep
     - 327 ohm.m
     - 566 ohm.m
     - 900 ohm.m
   * - Fracture at 88 m, 10 to 22 m deep
     - 163 ohm.m
     - 161 ohm.m
     - 120 ohm.m
   * - Clay, from 165 to 190 m
     - 28 ohm.m, 50 mV/V
     - 28 ohm.m, 50 mV/V
     - 25 ohm.m, 50 mV/V

The fracture and the clay were there from the start, because many good measurements see them. What the bad electrode
added is the low between the rock at 110 m and at 150 m. It looks like a second fracture, and a borehole could go there.
The green spots at the surface of the chargeability were false too.

The corrected values are not the true ones either. A smooth section mixes the thin surface with the layer under it: this comes
from the method and not from the noise.

Without any correction
----------------------

What if you invert at once, as most people do? *Less weight to doubtful data* is ticked from the start, and it protects
you: with it, the RMS of the first data is 3.6%, and most of the false zones are gone. Two reasons to correct the data all the same:

- the report can say which measurements were left out, and why;
- the bad electrode is known. You can check it before you leave the field, and measure again.

So the order is: look, correct, invert, check the errors. Then save the steps with **Save the steps**, if the other lines come from the same
day and the same instrument.

:ref:`app-processing` describes the window, :ref:`app-processing-steps` lists all the steps, and :ref:`app-statistics` the tables and figures.
