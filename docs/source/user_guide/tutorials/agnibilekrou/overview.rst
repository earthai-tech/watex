.. _tutorial-agnibilekrou-overview:

Area, papers and steps
======================

The department of Agnibilékrou is in the east of Côte d'Ivoire. Schist covers most of it, with some granite. Water is in the
fractures of these rocks and in the weathered zone above them, so a borehole must meet a fracture.

Dr Kouadio Florentin Tani and his colleagues looked for these fractures in three villages. This tutorial does the complete work on their
field data with WATex: maps, profiles, soundings and boreholes. It ends with a program for the field team: where to go first, what to measure there, and how
deep to drill.

.. figure:: /images/tutorials/agnibilekrou/decision.png
   :alt: Satellite map of N'guessankro with the lines, the conductive axes and the place to check first.
   :align: center
   :width: 85%

   The end of the study, for one of the three villages.

Papers and data
---------------

The survey is described in three papers. The first one gives the maps and the fractures, the second one the polarization:

.. paper:: Tani et al. (2020)
   :doi: 10.9790/0990-0802010720

   Tani, K. F., Kouakou, E. G., Adingra, M. P. K., Yao, N. E., Kouamé, L. N. (2020). Contribution of Landsat 7 ETM+ satellite images and electrical
   methods to the structural mapping of the aquifer system of Agnibilékrou Department (East of Côte d'Ivoire). *IOSR Journal of
   Applied Geology and Geophysics*, **8** (2), 7-20.

.. paper:: Tani et al. (2024)
   :doi: 10.30574/wjarr.2024.24.2.3327

   Tani, K. F., Sombo, A. P., Ndri, K. A., Assie, K. R. (2024). Contribution of induced polarization to the identification of
   mineralization in the Agnibilékrou Department (Eastern Côte d'Ivoire). *World Journal of Advanced Research and Reviews*,
   **24** (2), 133-139.

The third one gives the thickness of the weathered zone, from soundings and boreholes: Tani, K. F., Kouamé, L. N., Sombo, A. P., Bamba, M. K.,
Bié, R. G. (2020). `Characterization of the alteration profile of fractured aquifers in the Agnibilékrou department (East Côte d'Ivoire)
<https://www.journalijdr.com/characterization-alteration-profile-fractured-aquifers-agnibilekrou-department-east-cote-d%E2%80%99ivoire>`_.
*International Journal of Development Research*, **10**.

An earlier paper maps the large fractures of the department from the air: Tani, K. F., Kouamé, L. N., Djroh, S. P., Kouakou, E. G., Aka, E., Sombo, B. C.
(2017). `Aeromagnetism contribution to the structural identification of the aquifer system of Agnibilékrou Department
<https://www.ijset.net/journal/2001.pdf>`_. *International Journal of Science, Environment and Technology*, **6**, 3548-3564.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - File
     - Content
   * - ``siakakro_map.csv``, ``nguessankro_map.csv``, ``mossikro_map.csv``
     - Voltage, current and chargeability on eleven lines each
   * - ``boreholes.csv``
     - 47 boreholes of the department
   * - ``soundings.csv``
     - 14 soundings
   * - ``profiles.csv``
     - Twelve profiles in six villages, read from their curves to about 2%

.. important::

   These files are not public. The pages show the code, the real results and the figures, but you cannot run them on the same files. To try each
   step now, use your own survey, or the simulated files of the command ``watex example erp-map``.

What you will learn
-------------------

- read a gradient survey, with its repeated rows and its negative voltages;
- check the distance AB with the voltages, because it can draw false zones;
- draw the maps, and find the zones that continue from one line to the next;
- find the direction of a fracture with two parallel profiles;
- say which depths a sounding really gives, and complete it with boreholes;
- use older boreholes to plan the depth of the next one;
- say clearly where the data are not enough.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Page
     - Result
   * - :doc:`survey_files`
     - Three clean maps, computed again with AB = 3000 m
   * - :doc:`maps`
     - Three villages with different rocks and different clay
   * - :doc:`axes`
     - One clear axis at N'guessankro, and ideas at Siakakro and Mossikro
   * - :doc:`profiles`
     - Two directions of fractures, within 12 degrees
   * - :doc:`soundings`
     - Solid rock below about 30 to 50 m, if the boreholes help the curves
   * - :doc:`boreholes`
     - 80% of the boreholes in schist meet water in the first 38 m under the weathered zone
   * - :doc:`drilling`
     - One place to check first, and boreholes of 70 to 90 m

You need WATex and about one hour. Each page runs alone, in the folder that holds the files.
