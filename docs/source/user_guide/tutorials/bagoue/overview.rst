.. _tutorial-bagoue-overview:

Site, paper and steps
=====================

The Bagoue region is in the north of Côte d'Ivoire, on hard and old rocks. Water is only in the fractures and in the weathered zone above them, so many boreholes are dry. Between 2012 and 2014,
two national programmes of water supply measured resistivity profiles and soundings there before drilling.

This tutorial takes the measurements of one site, Gbalo, near Kouto, and the 431 boreholes of the region. It does the complete work of a geophysicist: check the files, find the anomalies, find the layers, learn from the known
boreholes, and choose the points.

.. figure:: /images/tutorials/bagoue/decision.png
   :alt: Map of the west of Gbalo with the two proposed points.
   :align: center
   :width: 85%

   The end of the study: one point to drill, and one to measure again.

Paper and data
--------------

The study follows the paper that created the features and the prediction of WATex:

.. paper:: Kouadio et al. (2022)
   :doi: 10.1029/2021WR031623

   Kouadio, K. L., Kouame, L. N., Drissa, C., Mi, B., Kouamelan, K. S., Gnoleba, S. P. D., Zhang, H., Xia, J. (2022). Groundwater flow rate prediction from
   geo-electrical features using support vector machines. *Water Resources Research*, **58**, e2021WR031623.

The raw data are online, and free to use with their citation:

.. paper:: Bagoue dataset, Kouadio et al. (2021)
   :doi: 10.5281/zenodo.5571534
   :kind: data

   Kouadio, K. L., Kouame, L. N., Mi, B., Gnoleba, S. P. D., Kouamelan, K. S. (2021). Bagoue dataset-Cote d'Ivoire: Electrical profiling, electrical sounding and
   boreholes data (v0.1). Zenodo. License CC BY 4.0.

The archive holds many sites, as Excel sheets of the field. For this tutorial, the sheet of Gbalo was written in two small files, without any change of the values:

- :download:`gbalo_profiles.csv <data/gbalo_profiles.csv>`, 210 stations on eleven lines;
- :download:`gbalo_soundings.csv <data/gbalo_soundings.csv>`, four soundings.

The 431 boreholes come with WATex, in :func:`~watex.datasets.load_bagoue`.

.. important::

   The authors changed the coordinates in the published files, to protect the places. The distances inside a site
   look right, but the maps of this tutorial do not show where Gbalo is. No borehole can be placed with them.

What you will learn
-------------------

- find values that were filled in, and use the crossings of the lines to check a survey;
- describe the anomaly of a profile, at the lowest station or at your own;
- choose the number of layers of a sounding, and say which depths are not known;
- find a column that gives the answer away in a table of boreholes;
- reproduce the prediction of the paper, and use it for a new site;
- join all this in a proposal for the drilling team.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Page
     - Result
   * - :doc:`survey_files`
     - Seven of the eleven lines are kept
   * - :doc:`profiles`
     - The widest anomaly is on line 9
   * - :doc:`soundings`
     - A conductive zone goes down to 37 m under it
   * - :doc:`boreholes`
     - Half of the boreholes give too little water, and two columns are not reliable
   * - :doc:`prediction`
     - The survey says if a borehole passes 1 m3/h four times out of five
   * - :doc:`drilling`
     - One point to drill, one to measure again

You need WATex and about one hour. Each page can be run alone, in the folder that holds the two files.
