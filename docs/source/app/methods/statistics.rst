.. _app-statistics:

Statistics of the data
======================

Are these data good enough to invert? Before you spend a day on a section, press **Statistics** (F8) on a sounding, a
profile or a line.

.. figure:: /images/app/noisy_quality.png
   :alt: The score of a line, a bar for each check, and the list of the tables and figures on the left.
   :align: center
   :width: 100%
   :figclass: wx-window

   A line with one bad electrode and some spikes: 72 of 100.

Score
-----

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Score
     - What to do
   * - 80 and more
     - Invert. Read the advice, if there is one
   * - 60 to 80
     - Look at the lowest bar, and correct what it names
   * - 40 to 60
     - Correct before the inversion, and say it in the report
   * - Below 40
     - Look for the cause in the field: contacts, cables, a power line. Measure again if you can

The score is between the mean of the checks and the worst one, so one serious problem is enough to lower it. Its limits are a choice
of WATex and not a standard: use it to compare your own lines, not to accept or refuse a survey.

Five views to begin with
------------------------

SBC has more than 40 tables and figures, and most days need five:

1. **Quality score**: where to begin.
2. **Suspicious measurements**, the figure: single points are spikes, and points on a slanted line are an electrode.
3. **Quality of each electrode**: a bar that stands alone is a bad contact. Several high bars side by side are a change in the ground.
4. **Repeats and reciprocals**, if you measured them: the true error of the data. Write it in *Error of the data*.
5. **Before and after**: the difference from the neighbors must fall, and the median must not move much.

In the window
-------------

- The box at the top chooses between the data after the steps and the data of the file.
- SBC only lists what the data allow. A file without current and voltage has no figure of the instrument.
- Some views have options under the list, such as the value to draw.
- The disk above a figure saves it, and **Save the table** writes CSV or Excel.

All the tables and figures
--------------------------

*Quality* and *Operation* are about the survey, and the three other families about the ground.

Quality
~~~~~~~

.. sbc-statistics:: Quality

Operation
~~~~~~~~~

.. sbc-statistics:: Operation

Values
~~~~~~

.. sbc-statistics:: Values

Space
~~~~~

.. sbc-statistics:: Space

Relations
~~~~~~~~~

.. sbc-statistics:: Relations

The chapter :ref:`guide-statistics` explains the calculations, with examples in Python.
