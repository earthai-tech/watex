.. _guide-ert-real-hills:

ERT: Long lines over hills, with real data
==========================================

This page inverts two long lines that were published with their measurements and their topography. You can download the same files and do it again. For a real line **under water**, see
the lake of :ref:`guide-ert-water`.

Give the elevation of the ground
--------------------------------

A table with the distance along the line and the elevation is enough:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> flat = wx.make_survey("dipole_dipole", n_electrodes=24, spacing=20)
   >>> hill = pd.DataFrame(
   ...     {"x": [0, 200, 320, 460], "elevation": [845, 880, 930, 975]}
   ... )
   >>> line = flat.with_topography(hill)
   >>> float(line.electrodes["elevation"].max())
   975.0

A file of BERT, pyGIMLi or RES2DINV that has the topography needs nothing more.

A line of 940 m up a mountain front
-----------------------------------

The San Ramón fault is at the foot of the Andes, in Santiago (Chile). G. Yáñez and his team put 48 electrodes there, one each 20 m, and measured their elevation with a differential GPS.
The ground rises by 154 m. Ten readings were made for each measurement. The page keeps the 352 measurements, of 737, whose readings change by less than 50 percent: the others are mostly
the deepest ones, with a very small voltage.

.. code-block:: python

   ert = wx.ERT(error="auto", flatness=2).fit(line)

.. figure:: /images/user_guide/ert_real_hills.png
   :alt: Two sections of the San Ramón line. Both have a resistive cover from 0 to 550 m and a conductive ground from 620 to 850 m. Only the first one follows the slope.
   :align: center
   :width: 100%

   Top: with the topography. Bottom: the same measurements, taken as flat ground.

- **What the section shows:** a cover of 90 to 300 ohm.m, 15 to 30 m thick, on the lower slope. From 620 to 850 m, the ground has only 10 to 40 ohm.m. The authors also describe zones of low
  resistivity below the scarps of the fault, and read them as places with thicker sediments.
- **Without the topography**, the resistivity usually changes by 9 percent, and by more than 50 percent in 1 block of 20.
- **The misfit does not warn you:** it is 3.5 percent with the topography and 3.7 percent without it. Always give the topography.

A line of 146 electrodes
------------------------

At Hartoušov (Czech Republic), carbon dioxide from the depth comes out of the ground. T. Nickschick and his team measured 744 m there, with an electrode each 5 m. The ground rises by 20 m.

.. code-block:: python

   line = wx.read_ert("P2_Hartousov.ohm")

.. warning::

   In this open file, half of the measurements (2597 of 5217) lost their power of ten: all their resistances are between 1.00 and 9.99 ohm. The script of this page leaves them out, and keeps the
   other 2620. With them, the misfit is above 200 percent. When a misfit is so high, look at the measurements before the settings.

.. figure:: /images/user_guide/ert_real_long_line.png
   :alt: Section of the Hartoušov line. A resistive layer of about 15 m covers a conductive ground, and becomes thicker after 400 m.
   :align: center
   :width: 100%

   2620 real measurements, with a misfit of 4.8 percent. The inversion needs 1.5 GB of memory and about 2 minutes on 4 processor cores.

The published section and this one tell the same:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - In the paper
     - In WATex
   * - A layer of more than 150 ohm.m, about 15 m thick, on a conductive ground
     - 100 to 330 ohm.m down to 15 m, then mostly 20 to 100 ohm.m, between 0 and 500 m
   * - This layer becomes much thicker from about 400 m to the east
     - It is about 50 m thick after 500 m
   * - Vertical shapes like plumes, perhaps where the gas rises
     - More resistive columns near 130, 280 and 440 m

Compare with another program
----------------------------

pyGIMLi inverted the same measurements, with the same topography and its own mesh and settings:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Line
     - Correlation of the two sections
     - Usual difference
   * - San Ramón, 940 m
     - 0.97
     - 11 percent
   * - Hartoušov, 744 m
     - 0.89
     - 21 percent

This shows that two programs agree. It does not prove what is in the ground: this page compares with no borehole.

Sources
-------

- G. Yáñez and others (2020), Shallow anatomy of the San Ramón fault (Chile) constrained by geophysical methods, *Tectonics*, `doi:10.1029/2020TC006294 <https://doi.org/10.1029/2020TC006294>`__.
  Data: `doi:10.5281/zenodo.3784833 <https://doi.org/10.5281/zenodo.3784833>`__, CC BY 4.0.
- T. Nickschick and others (2019), Large-scale electrical resistivity tomography in the Cheb Basin (Eger Rift) at an ICDP monitoring drill site to image fluid-related structures, *Solid Earth* 10, 1951,
  `se.copernicus.org/articles/10/1951/2019 <https://se.copernicus.org/articles/10/1951/2019/>`__, CC BY 4.0. Data: `doi:10.5281/zenodo.3485127 <https://doi.org/10.5281/zenodo.3485127>`__, CC BY 4.0.

.. code-dropdown:: /../scripts/check_real_long_line.py
   :language: python
   :title: View the script of this page
