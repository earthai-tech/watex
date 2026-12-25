.. _tutorial-chaling-overview:

Site, paper and steps
=====================

In November 2020, brown water came out of the drain under the dam of the landfill of Chaling county, in Hunan, China. It held too
much ammonia. The landfill has a plastic membrane under the waste, so the membrane was probably broken. But where?

A team of Hunan province measured 22 resistivity lines on the waste in the next two months. This tutorial takes 20 of them, and does the complete work: check the files, invert
the lines, compare them, test each zone, write a proposal for the repair team, and compare it with the excavation.

.. figure:: /images/tutorials/chaling/resistivity_map.png
   :alt: Resistivity between 16 and 27 m on a satellite image of the landfill.
   :align: center
   :width: 95%

   Resistivity between 16 and 27 m under twelve of the lines. The blue body beside zone 2 is the most conductive ground of the site.
   A torn membrane was found there.

Paper and data
--------------

.. paper:: Liu et al. (2024)
   :doi: 10.1016/j.jenvman.2024.122130

   Liu, R., Jiang, S., Ou, J., Kouadio, K. L., Xiong, B. (2024). Multifaceted anomaly detection framework for leachate monitoring in landfills.
   *Journal of Environmental Management*, **368**, 122130.

The field work is described in the survey report, in Chinese: *Leak detection at the domestic waste landfill of Chaling county*, Team 405, Bureau of Geology and
Mineral Exploration of Hunan Province, February 2021.

.. important::

   The measurements and the positions of the lines are not public. The pages show the code, the real results and the figures, but you cannot run them on the same
   files. To try each step now, use your own lines, or the simulated files of :ref:`the chapter on ERT <guide-ert>`.

The survey has 22 lines. The files of two of them were not found, so the study uses twenty, and a second series for five of them. ``sections.csv`` is a file that the
study itself writes, on the page :doc:`all_lines`. ``positions.csv`` holds the two ends of each line.

What you will learn
-------------------

- find the bad lines of a survey before any inversion;
- use lines measured twice to know the real precision;
- compare the lines where they cross, and leave out those that do not agree;
- draw the base of the waste on a map;
- test if the data really need a zone;
- find unusual measurements by vote, as in the paper;
- draw the lines and the results on a satellite image;
- say to a client what is known, and what is not.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 8 32 60

   * - Step
     - Page
     - Result
   * - 1
     - :doc:`survey_files`
     - Four lines are noisy, and four are very clean
   * - 2
     - :doc:`one_line`
     - Waste of 15 to 27 m over shale, and little information below
   * - 3
     - :doc:`all_lines`
     - The 2000 and 3000 lines agree where they cross; the 1000 lines do not
   * - 4
     - :doc:`leaks`
     - A long trough crosses the 2000 lines
   * - 5
     - :doc:`certainty`
     - The trough is real down to 25 m; zone 1 of the report can't be tested
   * - 6
     - :doc:`votes`
     - MADF finds two zones on G2010; on noisy lines, about half of the unusual measurements are bad
   * - 7
     - :doc:`proposal`
     - One place to check first, and five things to do in order
   * - 8
     - :doc:`excavation`
     - The leak was in the trough, about 25 m from our point
   * - 9
     - :doc:`volume`
     - One ground explains twelve lines in two directions

Next: :doc:`survey_files`.
