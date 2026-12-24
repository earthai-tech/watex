.. _app-processing-steps:

Steps of the processing
=======================

This page lists the steps of the window :ref:`Process the data <app-processing>`, with the words that SBC shows. You do not
need all of them. Start from what you see.

Choose a step
-------------

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - What you see
     - Step
   * - A single point far from the others
     - *Spikes* on a sounding or a profile, *Spikes against the neighbours* on a line
   * - Slanted lines of bad points on a line
     - *Bad electrodes*
   * - Values below zero
     - *Negative resistivities*. If all are negative, *Exchange the sign*
   * - The bottom of the section is only noise
     - *Large geometric factor*, or *Range of pseudo-depth*
   * - The curve of a sounding jumps when MN changes
     - *Join the MN segments*
   * - The curve of a sounding rises too fast
     - *Rise steeper than 45 degrees*
   * - All the values are 10 times too large
     - *Multiply by a factor*
   * - The instrument measured each value two times
     - *Average the repeats*
   * - AB and MN were exchanged for a second reading
     - *Reciprocals that disagree*, then *Error from the reciprocals*, then *Average the repeats*
   * - The spacing in the file is not the one of the field
     - *Correct the spacing*
   * - The phase grows with the frequency, more and more
     - *Coupling between the cables*
   * - One frequency is bad on the whole line, near 50 Hz for instance
     - *Remove some frequencies*, or *Power lines*

Work in this order: first the places and the sign, then what is rejected, then the averages and the smoothing, and the errors at
the end. :ref:`app-noisy-line` does it on a file that you can download.

Soundings
---------

.. sbc-steps:: sounding

Profiles
--------

.. sbc-steps:: profile

ERT and IP lines
----------------

.. sbc-steps:: line

SIP lines
---------

These come with those of ERT and IP that fit the data.

.. sbc-steps:: spectral
   :without: line

SSIP recordings
---------------

These also come with those of ERT and IP that fit the data.

.. sbc-steps:: recordings
   :without: line

Options
-------

Each step has its options under the list, with their usual values. An empty box means that SBC finds the value in the
data. To write a value by hand, or to reject one row, use the :ref:`table of the measurements <app-measurements>`: SBC
writes it in the same history.

In Python, the steps have the same options, and ``DataProcessor.recipe`` reads the file of **Save the steps**. The chapter
:ref:`guide-processing` measures what each step does on data whose errors are known.
