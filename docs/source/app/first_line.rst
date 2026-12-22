.. _app-first-line:

First inversion
===============

Two places on a line conduct the current equally well. One is a fracture with water, the other
is clay. Which one do you drill? This page answers with an example that is inside SBC. It takes
five minutes, and your own line follows the same steps.

1. Open the data
----------------

Choose ``File > Examples > Simulated ERT and IP line``. For your own line, press **Open**, or
drop the file on the window.

.. figure:: /images/app/line_measured.png
   :alt: The measured resistivity and chargeability, with the table of the measurements.
   :align: center
   :width: 100%
   :figclass: wx-window

   The line after it is opened. The figure shows what was measured, and the table below has one
   row for each measurement.

This first drawing is not yet the ground. It puts each measurement under the middle of its
electrodes, so one zone looks like two legs that go down on each side. The inversion removes
this effect.

Look for points that do not agree with their neighbors. Untick **Use** in the table to leave one
out.

2. Press Invert
---------------

The settings on the right have usual values, and they are good for a first try. Press **Invert**,
or F5.

.. figure:: /images/app/line_during_inversion.png
   :alt: The bar, the log of the iterations and the curve of the misfit during an inversion.
   :align: center
   :width: 100%
   :figclass: wx-window

   The fourth iteration. The tab ``Messages`` has the bar, the time, one line for each iteration
   and the curve of the misfit.

The misfit is compared with the error of the data. Here it goes from 16 to 1.9 in four
iterations. When it is about 1, the section explains the measurements as well as their error
allows. **Stop** ends a long calculation after its current step.

3. Read the sections
--------------------

.. figure:: /images/app/line_result.png
   :alt: The inverted sections of the resistivity and of the chargeability.
   :align: center
   :width: 100%
   :figclass: wx-window

   The result: the resistivity of the ground above, its chargeability below.

The resistivity shows two conductive zones, near 45 m and 105 m. The chargeability shows only one
of them, at 105 m. Clay polarizes and water in a fracture almost does not, so the place to study
first is the one at 45 m.

Before you believe a section, make three checks with ``Sections to show``:

- **Measured** and **calculated** must look the same.
- **Misfit of the resistivity** must not have a line of bad points, which is the sign of a bad
  electrode.
- **What the measurements see** must not be low at the place that you want to drill.

4. Keep the result
------------------

``File > Save project`` writes a project (``.sbc``) with the data, the settings and the sections.
``File > Save the figure`` gives a picture for a report, and ``File > Export results`` a table for
Excel.

Press **Figure alone** (F11) when you want to show the section to others: the panels fold, and
the same button brings them back.

.. figure:: /images/app/line_figure_alone.png
   :alt: The two sections alone in the window.
   :align: center
   :width: 100%
   :figclass: wx-window

   The same line with all the panels folded.

:ref:`app-lines` explains each choice for your own lines, and the study
:doc:`/examples/water_or_clay` answers the same question in Python.
