.. _app-processing:

Process the data
================

The inversion is the last step. A bad reading becomes a false body in the ground, so SBC corrects the data first.
Open a sounding, a profile or a line, and press **Process** (F7).

.. figure:: /images/app/processing_step.png
   :alt: The window of the processing, with a step, its effect on the line, and the history.
   :align: center
   :width: 100%
   :figclass: wx-window

   A step on a line, before it is applied. The crosses are what it would reject.

Do a step
---------

- Choose a step on the left. SBC only shows those that fit the data.
- Write its options. The figure shows at once what the step would do.
- For SIP, choose above the figure which frequency it shows.
- Press **Apply**. The step goes to the table under the figure, with what it did.

The steps are in five families: *Edit*, *Reject*, *Correct*, *Smooth* and *Errors*. :ref:`app-processing-steps` lists them all, and
says which one fits what you see. :ref:`app-noisy-line` uses them on a file to download.

The guide explains the calculations, for :ref:`soundings and profiles <guide-processing-points>`, for
:ref:`lines <guide-processing-lines>`, and for :ref:`several frequencies <guide-processing-spectra>`.

Choose points with the mouse
----------------------------

Press **Reject with the mouse**, then click a point, or draw a rectangle around several. **Take back with the mouse**
does the opposite on the crosses. Press the button again to stop.

Undo, today or another day
--------------------------

**Undo** takes back the last step, **Redo** does it again, and **Undo all** returns to the data of the file. The
project keeps the first data and all the steps, so you can undo a correction one month later. The changes in the
:ref:`table of measurements <app-measurements>` are steps too.

Same steps on other data
------------------------

**Do the same on the others** repeats the steps on all the items of the same kind in the project. **Save the steps**
writes them in a file, and **Steps of a file** reads it in another project. What you chose by hand is left out, because
row 12 is something else on another line.

Quality of the data
-------------------

Press **Statistics** (F8), or the second tab of the window. The quality of the data comes first, from 0 to 100, with the
most important advice. Hold the mouse on it to read them all.

Choose a table or a figure on the left. At the top, choose the data after the steps or the data of the file, and compare.
**Before and after** shows both.

.. figure:: /images/app/processing_statistics.png
   :alt: The quality of a line with a bar for each check, and the list of the tables and figures.
   :align: center
   :width: 100%
   :figclass: wx-window

   The quality of the same line, the worst check on top. A table can go to Excel.

The page :ref:`app-statistics` says which views to begin with, and lists them all.

.. warning::

   Do not reject a measurement only because it looks strange. Two or three neighbors that agree are often a real body.
