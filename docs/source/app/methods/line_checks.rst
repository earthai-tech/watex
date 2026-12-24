.. _app-line-checks:

Errors and iterations
=====================

One RMS for a whole line hides much. Two figures of the menu ``Line`` show where it comes from. They are ready after
the inversion of a line.

Errors of the measurements
--------------------------

``Line > Errors of the measurements`` counts how far each measurement is from what the section gives.

.. figure:: /images/app/errors_window.png
   :alt: Bars with the number of measurements for each difference. The largest ones are red.
   :align: center
   :width: 80%
   :figclass: wx-window

   Three measurements of the example were spoiled on purpose. SBC finds these three.

Most of the measurements are below 5%. A few stand apart, on the right. Write the largest difference that you
accept, and press ``Do not use these measurements``. Then press **Invert** again. The measurements stay in the
project: Ctrl+Z brings them back.

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - What is far
     - What it often is
   * - One measurement alone
     - A bad contact. Leave it out
   * - Several neighbors, all too high or all too low
     - A true body of the ground. Keep them
   * - A diagonal in the section *Misfit of the resistivity*
     - One bad electrode. See :ref:`app-processing`

``Keep neighbors that agree`` does this choice, and is on from the start. In the figure, eight measurements are above the
limit, but five of them are neighbors above the clay. They are good. They only seem far because *Less weight
to doubtful data* took them for errors. Without this box, the same five differ by 2% or less.

So when a group of neighbors is far, invert once without *Less weight to doubtful data*, and compare the two sections.

.. warning::

   Do not take out measurements until the RMS is beautiful. A few percent of them is usual. With more, you remove
   the ground and not the noise.

RMS after each iteration
------------------------

.. figure:: /images/app/rms_window.png
   :alt: The RMS falls quickly in the first iterations, then stays the same.
   :align: center
   :width: 75%
   :figclass: wx-window

   The last two iterations change almost nothing: the calculation had finished.

If the line still goes down at the end, increase *Iterations* and invert again. If it stops far above the error of the
data, look at the errors first.

Sections of the first iterations
--------------------------------

Under *Sections to show*, choose an iteration:

.. figure:: /images/app/line_iterations.png
   :alt: The section after the first, the third and the last iteration.
   :align: center
   :width: 100%
   :figclass: wx-window

   After 1, 3 and 7 iterations. The two zones are there early, then their limits become clearer.

A zone that is there from the first iterations comes from many measurements. A small spot that only appears in the
last ones can come from the noise.
