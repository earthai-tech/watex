.. _app-report:

Preparing the report
====================

The client did not see the field, and often does not know what an ohm.m is. The report must say
where to drill, why, and what is still unknown. This page goes from the results of SBC to this
document, with the village of the :ref:`complete study <app-study>`.

.. _app-report-write:

Let SBC write the report
------------------------

``File > Write the report`` makes a complete document in **Word** or **PDF**. You write what only you know. SBC adds the rest.

.. figure:: /images/app/report_window.png
   :alt: The window of the report, with the title, the client, the author, the reviewer, the conclusion, what is not sure, and the items to show.
   :align: center
   :width: 70%

   Your part of the report. SBC keeps these words in the project for the next one.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Part
     - What it holds
   * - 1. Conclusion
     - Your words. It says so if you left it empty
   * - 2. What was measured
     - Each item, with the measurements in use
   * - 3. Results
     - The figure of each item as its window shows it, and what the result can mean
   * - 4. What is not sure
     - Your words, and the limit of all electrical methods
   * - 5. How it was calculated
     - All the settings, the RMS and the versions
   * - 6. History
     - The steps, the files and their marks: see :ref:`app-history`
   * - 7. Signatures
     - A place for the author and the reviewer

.. figure:: /images/app/report_written.png
   :alt: The three pages of a report written by SBC, with two sections, the settings, the history and the signatures.
   :align: center
   :width: 100%

   The report of the example *Simulated ERT and IP line*, in PDF.

SBC warns in red when nobody has reviewed the report, and when the measurements changed after a calculation. Choose Word if you want to change
the text, and PDF to send it. The rest of this page helps you to write a good conclusion.

:download:`Download the example report </app/data/village_report.docx>` (Word, 3 pages). Its data are
simulated. Keep its order, and replace every number and the words in [brackets].

.. figure:: /images/app/report_pages.png
   :alt: Three pages of the example report: recommendation and method, sections, confidence.
   :align: center
   :width: 100%

   The example report. The place to drill is in the first lines.

The order of a report
---------------------

.. list-table::
   :header-rows: 1
   :widths: 30 42 28

   * - Part
     - What it says
     - Where to find it
   * - 1. Recommendation
     - The place, the reason, and the places to avoid. Many clients read only this part
     - Your decision
   * - 2. What was measured
     - The surveys, the array, the number of electrodes, the date, the weather and the quality of the data
     - Your field notes, the sheet *Method*, and :ref:`Statistics <app-statistics>`
   * - 3. How it was calculated
     - The software, the settings and the RMS
     - The sheet *Method*
   * - 4. What the ground looks like
     - Two or three figures, and a table of the zones
     - ``File > Print or save the figure`` and ``File > Export results``
   * - 5. What is sure, and what is not
     - The confidence in each point
     - Your comparisons
   * - 6. Files
     - What another person needs to do the work again
     - The data and the project ``.sbc``

Take the figures
----------------

1. Rename the item with F2. Its name is in the title of the figure, so ``Line 1, village`` is better
   than ``export_final2``.
2. In ``Sections to show``, keep what the text uses: ``Resistivity of the ground``, and ``Polarization of the
   ground`` if you measured it. The measured and the calculated sections go in an annex.
3. Choose ``File > Print or save the figure`` and **PNG**. 300 dots per inch are enough to print.
4. In Word, insert it with a width of 14 to 16 cm. If its letters are too small there, make the
   window of SBC narrower and save again: the letters keep their size, and the figure is smaller.

Under each figure, write what the reader must see, not only what it is. "Resistivity section" says
nothing. "Two conductive zones, but only the left one is polarized" says why the place was
chosen.

.. warning::

   The colors follow the values of each section. If the report has two lines, the same blue can be
   two different resistivities. Say it under the figures, or compare the numbers in the text.

Take the numbers
----------------

Choose ``File > Export results`` and **Excel**. The file has these sheets:

- *Results*, the layers of a sounding, the station of a profile, or the blocks of a line;
- for a sounding or a profile, the interpretation: *Ground*, or *Anomalies* and *Zones*, and the *Notes*;
- for lines in 3D, the *Bodies* and the *Boreholes*, and the *Notes*;
- *Method*, the settings, the RMS, the measurements in use, and the versions.

For a zone of a line, keep the rows between its two distances and its two depths, where ``in_figure``
is true. Then take the **median** of the resistivity, which one extreme block does not change:

.. list-table::
   :header-rows: 1
   :widths: 34 20 20 26

   * - Zone of the village
     - Median in the table
     - In the report
     - Chargeability
   * - 60 to 85 m, 4 to 12 m deep
     - 26.3 ohm.m
     - About 30 ohm.m
     - 55 mV/V
   * - 150 to 165 m, below 14 m
     - 167.0 ohm.m
     - About 170 ohm.m
     - 7 mV/V
   * - 100 to 135 m, below 18 m
     - 1837 ohm.m
     - About 1800 ohm.m
     - 6 mV/V

Two digits are enough. "171.9 ohm.m" promises a precision that no survey has. For a sounding,
give the interval of 95% with the value: "the second layer has 117 ohm.m, between 94 and 145".

For an ore body, give an interval of volume from several limits, and say *tonnes of rock*. The grade comes only from the cores:
see :ref:`app-ore`.

Give the place so that a driller finds it without you: the distance on the line, the coordinates
that your GPS gave there, and a mark on the ground. SBC knows only the distance.

Sentences to write, and to avoid
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 38 28

   * - Avoid
     - Write
     - Because
   * - There is water at 160 m
     - At 160 m, the values are those of fractured rock, probably with water
     - The survey measures a resistivity, not water
   * - The borehole will give 5 m³/h
     - The flow is not known before a :ref:`pumping test <guide-pumping>`
     - No electrical survey measures a flow
   * - The rock is at 9.78 m
     - The rock begins at about 10 m
     - The interval of this layer goes from 7 to 14 m
   * - Drill to 60 m
     - The section sees 25 m, and the zone goes on below. Decide the depth from the cuttings
     - What is below the figure is not measured
   * - The RMS is 2.9%, so the result is right
     - The RMS is 2.9%: the section explains the measurements
     - Another ground can explain them as well
   * - The place was chosen by the software
     - We chose 160 m, because the profile and the line agree there
     - The person who signs answers for the choice

Before you send it
------------------

- The place is the same in the first lines, in the figures and in the tables.
- Each number in the text is in a table or in a figure.
- A measurement that you left out is counted: *Method* says "640 of 666", and the text says why.
- If you changed layers by hand, or wrote a :ref:`known zone <app-known-zones>`, the report says it. *Method* names each zone.
- No figure has the option *All the blocks*: a reader can take its ends for measured ground.
- The section *What is sure, and what is not* has at least one "not known".
- A colleague who reads only the first page can say where to drill, and why.
- The project ``.sbc`` and the files of the field are saved with the report.
