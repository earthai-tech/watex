.. _tutorial-gravel-overview:

Site, files and steps
=====================

A company looks for sand and gravel under clay. It needs the thickness of the clay to remove, the volume of the gravel, and its shape in all directions. One section does not
give them. The team measures 13 parallel lines, close to each other, and one inversion in 3D uses all the measurements together.

.. figure:: /images/tutorials/gravel/block.png
   :alt: Block of the ground with an open corner. A red layer of gravel lies under blue clay.
   :align: center
   :width: 90%

   The result: clay in blue at the top, gravel in red, and the rock below in blue and green.

The site is simulated, so the true answer is known. The plan of the lines is that of a real survey, at Marfield Quarry in the United Kingdom:

Chambers, J. E., Wilkinson, P. B., Weller, A. L., Aumônier, J., Ogilvy, R. D., Williams, J. D. O., Meldrum, P. I., and Kuras, O. (2008). *Determining reserves of aggregates by
non-invasive electrical tomography (DRAGNET)*. British Geological Survey, report CR/08/040N. `Page of the report <https://nora.nerc.ac.uk/id/eprint/8649/>`__.

Files
-----

- One file for each line, from :download:`L01.csv <data/L01.csv>` to ``L13.csv``: the places of the electrodes ``a``, ``b``, ``m`` and ``n`` on the line (m), and the ``resistance`` (ohm).
  The others: :download:`L02 <data/L02.csv>`, :download:`L03 <data/L03.csv>`, :download:`L04 <data/L04.csv>`, :download:`L05 <data/L05.csv>`,
  :download:`L06 <data/L06.csv>`, :download:`L07 <data/L07.csv>`, :download:`L08 <data/L08.csv>`, :download:`L09 <data/L09.csv>`,
  :download:`L10 <data/L10.csv>`, :download:`L11 <data/L11.csv>`, :download:`L12 <data/L12.csv>`, :download:`L13 <data/L13.csv>`.
- :download:`electrodes.csv <data/electrodes.csv>`: the ``easting``, ``northing`` and ``elevation`` of each electrode (m).
- :download:`boreholes.csv <data/boreholes.csv>`: the ``top`` and the ``base`` of the gravel in four boreholes (m).

Put them in one folder, and start Python there.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`plan`
     - How many lines to measure, and what is lost with fewer
   * - :doc:`model`
     - The block of the ground, the volume of the gravel, and the check with the boreholes
   * - :doc:`in_sbc`
     - The same block without Python
