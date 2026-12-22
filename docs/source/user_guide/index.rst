.. _user-guide:

User guide
==========

The guide has six parts, from the field to the choice of a site. Open a chapter with its
arrow to see what it holds, or choose a method :ref:`by its picture <guide-pictures>`.

The examples use the data that come with WATex, or a ground that is simulated on the page,
so you can run them as they are. They all follow the same pattern: create an object, call
``fit``, read the results that end with an underscore. The reasoning behind each method is
in the :ref:`scientific background <theory>`, and complete studies are in the
:ref:`examples <examples>`.

.. toctree::
   :numbered: 3
   :maxdepth: 4
   :class: wx-outline wx-outline-root

   resistivity_methods
   polarization_methods
   modelling
   hydrogeology
   prediction
   automation

.. _guide-pictures:

.. rubric:: Methods in pictures
   :class: wx-rubric

.. rubric:: Electrical resistivity methods
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: ERP: resistivity profiling
      :img-top: /images/user_guide/profiling_gbalo_constraint.png
      :img-alt: Resistivity profiling (ERP)
      :link: profiling
      :link-type: doc

      A line of measurements finds the most conductive station, and describes the anomaly around it.

   .. grid-item-card:: VES: electrical sounding
      :img-top: /images/user_guide/sounding_boundiali_se4.png
      :img-alt: Vertical electrical sounding (VES)
      :link: sounding
      :link-type: doc

      One point, and the resistivity and thickness of each layer under it.

   .. grid-item-card:: ERT: resistivity section
      :img-top: /images/user_guide/ert_fracture_zone.png
      :img-alt: Electrical resistivity tomography (ERT)
      :link: ert
      :link-type: doc

      A section of the ground, with topography and with the measured, calculated and model views.

   .. grid-item-card:: Time-lapse ERT
      :img-top: /images/user_guide/ert_changes.png
      :img-alt: Time-lapse ERT
      :link: monitoring
      :link-type: doc

      The same line on several dates, and what changed under it.

.. rubric:: Polarization and self-potential methods
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: IP: induced polarization
      :img-top: /images/user_guide/ip_clay_salt_water.png
      :img-alt: Induced polarization (IP)
      :link: ip
      :link-type: doc

      Two places conduct equally well. The polarization says which one is clay.

   .. grid-item-card:: SIP: several frequencies
      :img-top: /images/user_guide/sip_relaxation_time.png
      :img-alt: Spectral induced polarization (SIP)
      :link: sip
      :link-type: doc

      Several frequencies, and the relaxation time of each zone.

   .. grid-item-card:: SSIP: spread-spectrum signals
      :img-top: /images/user_guide/ssip_cables.png
      :img-alt: Spread-spectrum induced polarization (SSIP)
      :link: ssip
      :link-type: doc

      All the frequencies in one signal, from the ``.SRS`` recordings to the section.

   .. grid-item-card:: SP: self-potential
      :img-top: /images/user_guide/sp_water_flow.png
      :img-alt: Self-potential (SP)
      :link: self_potential
      :link-type: doc

      Natural voltages show where the water leaves and arrives.

.. rubric:: Survey planning and rock physics
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: Survey planning and simulation
      :img-top: /images/user_guide/survey_design_two_arrays.png
      :img-alt: Survey planning and simulation
      :link: survey_design
      :link-type: doc

      Test an array on a simulated ground before the field.

   .. grid-item-card:: Rock physics
      :img-top: /images/user_guide/petrophysics_archie_cole_cole.png
      :img-alt: Rock physics
      :link: petrophysics
      :link-type: doc

      From resistivity to porosity, water and clay.

   .. grid-item-card:: Fast copy of a slow simulator
      :img-top: /images/user_guide/surrogate.png
      :img-alt: Fast copy of a slow simulator
      :link: surrogate
      :link-type: doc

      Learn a slow program, then search with it.

.. rubric:: Hydrogeology and water quality
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: Pumping tests
      :img-top: /images/user_guide/pumping_and_step_tests.png
      :img-alt: Pumping tests
      :link: pumping
      :link-type: doc

      What the aquifer carries and stores, and what the borehole can give.

   .. grid-item-card:: Hydraulic section between boreholes
      :img-top: /images/user_guide/hydraulic_section.png
      :img-alt: Hydraulic section between boreholes
      :link: between_boreholes
      :link-type: doc

      Where the water flows between two boreholes.

   .. grid-item-card:: Permeability between boreholes (MXS)
      :img-top: /images/user_guide/permeability_groups.png
      :img-alt: Permeability
      :link: permeability
      :link-type: doc

      Join logs and pumping tests with the mixture learning strategy.

   .. grid-item-card:: Water quality
      :img-top: /images/user_guide/water_piper_and_limits.png
      :img-alt: Water quality
      :link: water_quality
      :link-type: doc

      Drinking and irrigation limits, and the choice of a treatment.

.. rubric:: Machine learning and choice of sites
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: Machine learning for the flow
      :img-top: /images/user_guide/learning_surveys.png
      :img-alt: Machine learning for the flow
      :link: learning
      :link-type: doc

      Predict the class of flow, and test the model in new areas.

   .. grid-item-card:: Uncertainty of a prediction
      :img-top: /images/user_guide/uncertainty_intervals.png
      :img-alt: Uncertainty
      :link: uncertainty
      :link-type: doc

      Give an interval with each prediction, and check that it keeps its promise.

   .. grid-item-card:: Ranking of drilling sites
      :img-top: /images/user_guide/exploration_bagoue_ranking.png
      :img-alt: Ranking of drilling sites
      :link: exploration
      :link-type: doc

      Rank the sites by their chance of enough water.

.. rubric:: Pipelines and plug-ins
   :class: wx-subrubric

.. grid:: 1 2 3 4
   :gutter: 3
   :class-container: wx-gallery wx-methods

   .. grid-item-card:: Survey pipelines
      :img-top: /images/user_guide/pipeline_steps.png
      :img-alt: Pipeline
      :link: pipeline
      :link-type: doc

      Clean, measure and join the surveys of many sites, always in the same way.

   .. grid-item-card:: Plug-ins
      :img-top: /images/user_guide/plugin_roughness.png
      :img-alt: Plugins
      :link: plugins
      :link-type: doc

      Give your own method a name, and use it everywhere in WATex.
