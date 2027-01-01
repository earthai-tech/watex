.. _glossary:

Glossary
========

.. glossary::
   :sorted:

   collar
      Top of a borehole: its place on the map and its elevation. See
      :ref:`guide-borehole-tables`.

   core recovery
      Part of the core that came out of the ground, in percent of the length drilled. See
      :ref:`guide-borehole-core`.

   RQD
      Rock quality designation: part of the core in pieces longer than 10 cm, in percent.
      Under 50, the rock is poor. See :ref:`guide-borehole-core`.

   run of core
      Length that a driller cores before pulling the core out, often 1.5 m or 3 m.
      See :ref:`guide-core-runs`.

   true thickness
      Thickness of a body at a right angle to it. A borehole that crosses it at another
      angle shows a longer length. See :ref:`guide-borehole-intervals`.

   control samples
      Samples with a known answer, sent to a laboratory with the real ones: standards,
      blanks and duplicates. See :ref:`guide-assay-control`.

   ionic balance
      Difference between the positive and the negative ions of a water analysis, in
      percent of their sum. A large one means a wrong analysis, not a bad water. See
      :eq:`eq-ionic-balance`.

   MADF
      Multifaceted anomaly detection framework: the mean score of three detectors that look
      for unusual points, from 0 to 1. See :ref:`guide-madf`.

   break-even flow
      Flow of a water service at which its income pays its costs. Below it, the service loses money. See :ref:`guide-service-cost`.

   dewatering
      To pump the water out of a mine, or of a hole for a building, so that it stays dry. See :ref:`guide-pit-inflow`.

   false alert
      Alert without a real event. With too many of them, nobody goes to look any more. See :ref:`guide-water-alerts`.

   fouling
      Mud, algae or limestone that covers a probe and changes its value. See :ref:`guide-probe-correction`.

   leaching
      Water that goes through the soil under the roots and washes its salt. See :ref:`guide-water-shares`.

   tolerance limit
      Value that covers a chosen part of all the days, such as 95 percent, with a chosen confidence, although only some days were measured. See
      :ref:`guide-water-source`.

   treatment train
      Several treatments of a water, one after the other. See :ref:`guide-treatment-train`.

   jar test
      The same water in some jars, each with another dose of :term:`coagulant`, stirred and left to settle like a treatment plant. It gives the
      smallest dose that clears the water. See :ref:`guide-jar-tests`.

   coagulant
      A product, usually an aluminium or iron salt, that makes the small particles of a water stick together and settle.

   leachate
      Water that has crossed waste and carries its salts and its organic matter. It
      conducts the current well. See :ref:`guide-target`.

   Piper diagram
      Two triangles and a diamond that place a water by its main ions. Samples of one
      origin are close together. See :ref:`guide-water`.

   sodium adsorption ratio
      Sodium compared with calcium and magnesium (SAR). A high one closes the pores of
      the soil that is irrigated.

   apparent resistivity
      Resistivity of the uniform ground that would give the measured voltage. It mixes
      all that the current crosses, so it is not the resistivity of a layer. See
      :ref:`theory-resistivity`.

   assay
      Measurement of the metal in a sample of core or of rock, by a laboratory. See
      :ref:`guide-ore`.

   balanced accuracy
      Mean of the part of right answers in each class. A class with few boreholes
      counts as much as the others. A guess gets 1 divided by the number of classes.

   CEC
      Cation exchange capacity: how many ions the clay of a rock can hold and exchange.
      It measures the electrical effect of the clay.

   chargeability
      Strength of the polarization. In the field, the voltage that remains after the
      current stops divided by the voltage before (mV/V). In the Cole-Cole model, a
      number from 0 to 1. See :ref:`theory-polarization`.

   conductive anomaly
      Part of a profile where the resistivity is lower than around it. In hard rock, it
      often marks a weathered or fractured zone.

   conformal prediction
      Way to put an interval around any prediction by counting the errors that the model
      made at known sites. See :ref:`theory-conformal`.

   coupling
      Voltage that the cable of the current creates in the cable of the measurement. It
      grows with the frequency and with the length of the cables. See
      :ref:`theory-coupling`.

   coverage
      For an interval, the part of the new sites whose real value is inside. For a
      section, how much the data depend on a block, 1 for the best one.

   drawdown
      Fall of the water level since the pump started (m).

   equivalence
      Different layers that give the same sounding curve. More measurements do not remove
      it; a borehole does.

   ERP
      Electrical resistivity profiling. The electrodes move together along a line. See
      :ref:`guide-profiling`.

   ERT
      Electrical resistivity tomography. Many electrodes along a line give a section of
      the ground. See :ref:`guide-ert`.

   formation factor
      Resistivity of a rock full of water divided by the resistivity of this water, without
      the effect of clay. It depends on the porosity.

   geometric factor
      Number that turns a resistance into a resistivity. It depends only on the places of
      the four electrodes (:eq:`eq-geometric-factor`).

   IP
      Induced polarization. It measures how much charge the ground stores, with the
      electrodes of ERT. See :ref:`guide-ip`.

   MXS
      Mixture learning strategy. It uses the layers without a measured permeability to help
      a model. See :ref:`theory-mxs`.

   normalized chargeability
      Chargeability divided by the resistivity (mS/m). It follows the surface of the grains,
      and so the clay, without the effect of the water.

   hydraulic conductivity
      How easily water crosses the ground, in m/s. It is the permeability coefficient K.
      Sand has about 1e-4 m/s and clay less than 1e-8. See :ref:`guide-between-boreholes`.

   time-lapse
      The same survey repeated at several dates, to see what changes. See
      :ref:`guide-monitoring`.

   Gaussian process
      Method that learns a smooth function from a few examples. Near an example it follows it,
      and it learns how far each parameter counts. See :ref:`guide-surrogate`.

   kriging
      Estimation of a value between the measurements, from those around it. The near ones count more. It
      also says how large the error can be. See :ref:`guide-block`.

   solver
      Program that computes the voltages, or the water levels, over a known ground. An
      inversion calls it many times. See :ref:`guide-solvers`.

   surrogate
      Fast copy of a slow calculation, learned from examples of its results. See
      :ref:`guide-surrogate`.

   ohmic area
      Area between the curve of a sounding and the line of a perfectly resistive basement
      (ohm.m\ :sup:`2`). It grows with the water in the fractures. See
      :ref:`theory-ohmic-area`.

   permeability coefficient
      How easily water crosses a rock, K, in m/s or m/day. Multiplied by the thickness of
      the aquifer, it gives the transmissivity.

   phase
      Delay of the voltage behind an alternating current (mrad). In WATex it is negative for
      a polarized ground.

   plug-in
      Method or step of another package that WATex finds by its name. See
      :ref:`guide-plugins`.

   porosity
      Part of a rock that is empty and can hold water, from 0 to 1.

   pseudo-fracturing index
      Number ``sfi``, from 0 to 1.41, that is large for an anomaly with two equal sides. See
      :ref:`theory-anomaly`.

   R2
      Part of the changes of a value that a model explains. 1 is perfect, 0 is no better than
      the mean, and it can be negative.

   relaxation time
      Time that the charges of a rock need to go back (s). Large pores have a long one. See
      :ref:`theory-cole-cole`.

   SIP
      Spectral induced polarization: IP at several frequencies. SSIP measures them all with
      one signal. See :ref:`guide-sip`.

   SP
      Self-potential: the natural voltages of the ground, partly made by moving water. See
      :ref:`guide-self-potential`.

   sediment rating curve
      Relation between the flow of a river and its concentration of suspended matter, often a power of the flow.
      See :ref:`guide-rating-curve`.

   specific capacity
      Flow for each metre of drawdown. It compares boreholes better than the flow alone.

   step test
      Pumping test with several flows, one after the other. It separates the losses of the
      borehole from those of the aquifer.

   storativity
      Volume of water that one square metre of aquifer gives when the level falls by one
      metre. It has no unit.

   surface conductivity
      Part of the conductivity of a rock that follows the surface of its grains, and not
      the water of its pores (S/m). It is large in clay. See :eq:`eq-surface-conductivity`.

   transmissivity
      Permeability coefficient times the thickness of the aquifer (m\ :sup:`2`/s). See
      :ref:`theory-pumping`.

   turbidity
      How much light the particles in the water stop, in NTU or a similar unit. It becomes a concentration with a
      curve from samples. See :ref:`guide-suspended-matter`.

   VES
      Vertical electrical sounding. The center stays and the current electrodes go farther
      away, to see deeper. See :ref:`guide-sounding`.

   water content
      Part of the volume of a soil or a waste that is water, from 0 to its porosity. See
      :ref:`guide-water-content`.
