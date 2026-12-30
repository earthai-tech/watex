.. _app-study:

A complete study
================

A village asks for a borehole, and has the money for one only. You have three surveys of the same
line. Do they agree on the place? This page goes from the files to the decision, with the
reasons that you would write in the report.

The ground is simulated, with 2% of noise, so the end of the page can say what was really there.

The files
---------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - File
     - What it holds
   * - :download:`village_profile.csv </app/data/village_profile.csv>`
     - 14 stations, one every 10 m, with AB = 100 m and MN = 10 m
   * - :download:`village_line.csv </app/data/village_line.csv>`
     - A dipole-dipole line of 48 electrodes, one every 5 m, with resistance and chargeability
   * - :download:`village_topography.csv </app/data/village_topography.csv>`
     - The elevation of each electrode
   * - :download:`village_sounding.csv </app/data/village_sounding.csv>`
     - A sounding at 160 m, up to AB/2 = 70 m

Save them in one folder. The distances are the same in all of them.

1. The profile proposes a place
-------------------------------

Drop ``village_profile.csv`` on the window and press **Find the station**. The low is at 70 m, and it is
strong: 102 ohm.m, where most of the other stations have 340 to 600.

.. figure:: /images/app/study_profile.png
   :alt: The profile with its best station at 70 m, then at 160 m when 70 m is refused.
   :align: center
   :width: 100%
   :figclass: wx-window

   Left: the first answer, 70 m. Right: the answer after step 3, 160 m.

With only this profile, the borehole would be at 70 m. But the profile cannot say why the ground is
conductive there.

2. The line explains the low
----------------------------

1. Drop ``village_line.csv`` on the window.
2. Press **Topography**, open ``village_topography.csv``, and accept. The distances are horizontal, so
   leave the box of the slope empty.
3. Press **Invert**.

.. figure:: /images/app/study_line.png
   :alt: The section of the resistivity with two conductive zones, and the chargeability with only one.
   :align: center
   :width: 100%
   :figclass: wx-window

   Above: two conductive zones, near 70 m and 160 m. Below: only the first one is polarized.

The RMS is 2.9%, for an error of 3%: the section explains the data. Read both zones:

.. list-table::
   :header-rows: 1
   :widths: 24 24 24 28

   * - Zone
     - Resistivity
     - Chargeability
     - What it suggests
   * - 60 to 85 m
     - 28 ohm.m
     - 55 mV/V
     - Clay: very conductive, and polarized
   * - 150 to 165 m, below 14 m
     - 167 ohm.m
     - 7 mV/V
     - Weathered or fractured rock, with water
   * - Between them, below 18 m
     - 1840 ohm.m
     - 6 mV/V
     - Solid rock

The best station of the profile is on the clay. Clay holds water but does not give it to a borehole.

Is the second zone real? Ask again with *Blocky* limits:

.. figure:: /images/app/study_sharp.png
   :alt: The same line with blocky limits. The two conductive zones are still there.
   :align: center
   :width: 100%
   :figclass: wx-window

   With blocky limits, both zones stay at the same places.

It stays, from the weathered layer to the bottom of the section. The bottom is at about 25 m, and
nothing in these data says what is below.

3. The profile again
--------------------

Go back to the profile. Write ``70 clay`` in **No drilling at**, and press **Find the station** again.
SBC proposes 160 m, where the line has its second zone. Two surveys now agree, and the reason
to refuse 70 m is saved in the project.

4. The sounding, with care
--------------------------

Open ``village_sounding.csv`` and press **Invert**.

.. figure:: /images/app/study_sounding.png
   :alt: The sounding at 160 m with three layers.
   :align: center
   :width: 80%
   :figclass: wx-window

   Three layers at 160 m, with an RMS of 2.5%.

It says that a layer of 543 ohm.m begins at 9.8 m. The line shows no rock at this depth under 160 m.
Who is right? A sounding supposes flat layers, and this zone is only 15 to 25 m wide. When AB grows, the current
goes into the solid rock on both sides, and the sounding mixes it with the zone. So:

- its first 10 m are useful: a thin soil, then the weathered layer, as on the line;
- its depth of the rock is not that of the borehole. Do not write it in the report.

Even so, 543 ohm.m is low for the solid rock of this line, 1840 ohm.m. This agrees with a rock that is not solid
under 160 m.

5. The decision
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Question
     - Answer for the report
   * - Where
     - At 160 m on the line
   * - Why
     - The only conductive zone that goes down into the rock without a strong polarization. The
       profile and the line both show it
   * - Why not 70 m
     - The lowest resistivity of the line, but polarized like clay
   * - How deep
     - More than the 25 m that the section sees. The driller must follow the cuttings, and the data do not
       give a final depth
   * - What stays open
     - The flow. No electrical survey measures it: only a :ref:`pumping test <guide-pumping>` does

Then save the project, and make the figures: ``Resistivity of the ground`` and ``Polarization of the ground``
for the line, both answers for the profile. :ref:`app-report` makes a report of this study, with a Word file
to download.

What was really there
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - In the simulated ground
     - True
     - Found in SBC
   * - Clay
     - 60 to 85 m, down to 20 m, 25 ohm.m, 60 mV/V
     - The same place, 28 ohm.m, 55 mV/V
   * - Deep weathering
     - 145 to 170 m, down to 20 m, 120 ohm.m
     - Seen, with soft limits
   * - Fracture with water
     - 150 to 165 m, from 20 to 60 m, 150 ohm.m
     - Its top only
   * - Top of the solid rock elsewhere
     - 8 m
     - Between 9 and 13 m, with soft limits

The choice was right, and so was the caution: the fracture goes on to 60 m, far below what the line could see.

How much the village can take
-----------------------------

Suppose that the borehole at 160 m is 45 m deep, with the water at rest at 10 m and the pump at 25 m. A simulated test of
two days at 6 m³/h gives this answer:

.. raw:: html
   :file: ../../_static/home/story-pumping.svg

At 6 m³/h, the water reaches the pump in 7 days. At 4.4 m³/h, it stays above the pump for ten years. So a borehole that works
well for two days can still be pumped too much. See :ref:`guide-pumping`.

The data of this village were clean. :ref:`app-noisy-line` shows what to do when they are not.

On a real site, the ground is less simple and no page gives the answer. The order of the questions is the
same: a place, its reason, a second opinion, then what you still do not know.
