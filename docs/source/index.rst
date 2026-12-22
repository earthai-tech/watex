:html_theme.sidebar_secondary.remove: true

WATex documentation
===================

.. raw:: html

   <div class="wx-home">
   <section class="wx-hero">
     <div class="wx-wrap wx-hero-grid">
       <div>
         <p class="wx-hero-title">Find <em>groundwater</em>
           before you drill</p>
         <p class="wx-hero-text">WATex reads your electrical surveys and
           pumping tests, shows what is under the ground, and ranks the
           places to drill. It says how sure it is of each answer.</p>
         <p class="wx-actions">
           <a class="wx-btn" href="getting_started/quickstart.html">Run a
             first study</a>
           <a class="wx-btn wx-btn--plain"
              href="getting_started/index.html">Install</a>
           <a class="wx-btn wx-btn--plain"
              href="user_guide/index.html">User guide</a>
         </p>
       </div>
       <div>

.. raw:: html
   :file: _static/home/ground.svg

.. raw:: html

         <p class="wx-ground-note">The curve is measured. The ground under
           it is a drawing of what the low resistivity may mean.</p>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>What do you want to know?</h2>
       <p class="wx-lead">Start from your question. Each one leads to a
         method, with an example that runs as it is.</p>
       <div class="wx-questions">
         <a class="wx-question" href="user_guide/profiling.html">
           <b>Where should I drill on this line?</b>
           <span>Resistivity profile (ERP)</span></a>
         <a class="wx-question" href="user_guide/sounding.html">
           <b>How deep is the rock?</b>
           <span>Vertical sounding (VES)</span></a>
         <a class="wx-question" href="user_guide/ert.html">
           <b>What does the ground look like in section?</b>
           <span>Tomography (ERT)</span></a>
         <a class="wx-question" href="user_guide/ip.html">
           <b>Is it clay or water?</b>
           <span>Induced polarization (IP, SIP)</span></a>
         <a class="wx-question" href="user_guide/self_potential.html">
           <b>Where does the water move?</b>
           <span>Self-potential (SP)</span></a>
         <a class="wx-question" href="user_guide/survey_design.html">
           <b>Will my survey see the target?</b>
           <span>Simulation</span></a>
         <a class="wx-question" href="user_guide/pumping.html">
           <b>How much can this borehole give for years?</b>
           <span>Pumping tests</span></a>
         <a class="wx-question" href="user_guide/water_quality.html">
           <b>Can people drink this water?</b>
           <span>Water quality</span></a>
         <a class="wx-question" href="user_guide/exploration.html">
           <b>Which village should we drill first?</b>
           <span>Prediction and ranking</span></a>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>From the field to the borehole</h2>
       <p class="wx-lead">Five steps, each computed by WATex and drawn from
         its results.</p>
       <div class="wx-story">
         <div class="wx-steps" role="tablist" aria-orientation="vertical"
              aria-label="From the field to the borehole">
           <button class="wx-step" type="button" role="tab" id="step-profile"
                   aria-controls="scene-profile">
             <b>Choose a station</b>
             <span>The most conductive place of the line is where the rock
              may be broken.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-section"
                   aria-controls="scene-section">
             <b>See under the hill</b>
             <span>The section takes shape from 666 measurements, one
              iteration after the other.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-polarization"
                   aria-controls="scene-polarization">
             <b>Reject the clay</b>
             <span>Both zones conduct the current. Only the clay stores
              charges, so drill the other one.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-map"
                   aria-controls="scene-map">
             <b>Rank the villages</b>
             <span>A model learns from 320 boreholes and gives the order of
              fifty new sites.</span>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-pumping"
                   aria-controls="scene-pumping">
             <b>Set the pump</b>
             <span>The flow of the test empties the borehole too early. A
              smaller one lasts ten years.</span>
             <i class="wx-progress"></i></button>
         </div>
         <div class="wx-stage">
           <figure class="wx-scene" role="tabpanel" id="scene-profile"
                   aria-labelledby="step-profile">

.. raw:: html
   :file: _static/home/story-profile.svg

.. raw:: html

             <figcaption><span>Measured at Gbalo, line 3</span>
               <a href="user_guide/profiling.html">Profiles</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-section"
                   aria-labelledby="step-section">

.. raw:: html
   :file: _static/home/story-section.svg

.. raw:: html

             <figcaption><span>Simulated ground, <code>ERT</code></span>
               <a href="user_guide/ert.html">Sections</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-polarization"
                   aria-labelledby="step-polarization">

.. raw:: html
   :file: _static/home/story-polarization.svg

.. raw:: html

             <figcaption><span>The same ground, <code>IP</code></span>
               <a href="examples/water_or_clay.html">This study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-map"
                   aria-labelledby="step-map">

.. raw:: html
   :file: _static/home/story-map.svg

.. raw:: html

             <figcaption><span>Boreholes of Bagoue</span>
               <a href="examples/map_of_sites.html">This study</a></figcaption>
           </figure>
           <figure class="wx-scene" role="tabpanel" id="scene-pumping"
                   aria-labelledby="step-pumping">

.. raw:: html
   :file: _static/home/story-pumping.svg

.. raw:: html

             <figcaption><span>Example test, <code>PumpingTest</code></span>
               <a href="examples/supply_a_village.html">This study</a></figcaption>
           </figure>
           <button class="wx-pause" type="button" hidden>Pause</button>
         </div>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>One pattern for every method</h2>
       <p class="wx-lead">Create, <code>fit</code>, read the results. The
         outputs below are real: the documentation is run as a test at each
         change of the code.</p>
     </div>

.. container:: wx-try

   .. tab-set::

      .. tab-item:: Choose a station

         .. code-block:: pycon

            >>> import watex as wx
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> erp = wx.ResistivityProfiling(constraints={360: "waste site"})
            >>> print(erp.fit(line).summary())
            Electrical resistivity profiling
              station      320 m
              resistivity  930 ohm.m
              power        30 m
              magnitude    750 ohm.m
              shape        V
              type         NC
              sfi          1.073
              (note: Station 360 is more conductive, but it is within 30 m of a constraint.)

      .. tab-item:: Find the layers

         .. code-block:: pycon

            >>> sounding = wx.datasets.load_boundiali(sounding="SE4")
            >>> ves = wx.VerticalSounding(n_layers=3).fit(sounding)
            >>> print(ves.summary())
            Vertical electrical sounding
              resistivity  123.7, 34.83, 936.2 ohm.m
              thickness    0.8327, 29.25 m
              depth        0.8327, 30.08 m
              misfit       2.331 %
              ohmic_area   571 ohm.m2
              ohmic_ratio  0.09438
              (layer 1: 95% interval 108 to 142 ohm.m, 0.746 to 0.929 m thick)
              (layer 2: 95% interval 32.4 to 37.5 ohm.m, 24.7 to 34.7 m thick)
              (layer 3: 95% interval 160 to 5490 ohm.m)

      .. tab-item:: Test a survey

         .. code-block:: pycon

            >>> plan = wx.make_survey("wenner", n_electrodes=24, spacing=5)
            >>> mesh = wx.Mesh2D.from_survey(plan)
            >>> rho = mesh.fill(300)
            >>> rho[mesh.box(depth=(0, 5))] = 50
            >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
            >>> print(wx.ERT().fit(line).summary())
            Electrical resistivity tomography
              misfit      2.765 %
              abs_error   2.407 %
              n_data      54
              n_doubtful  2
              n_iter      6

      .. tab-item:: Chain the steps

         .. code-block:: pycon

            >>> def cut_peaks(profile):
            ...     rho = profile["resistivity"]
            ...     profile["resistivity"] = rho.clip(upper=1500)
            ...     return profile
            >>> line = wx.datasets.load_gbalo(line=3)
            >>> pipeline = wx.SurveyPipeline([cut_peaks, "erp"]).fit(line)
            >>> pipeline.station_, pipeline.fit_log_
            (360.0, ["Step 'cut_peaks' was applied."])

.. raw:: html

   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <div class="wx-columns">
         <div><h3>Learn</h3><ul>
           <li><a href="getting_started/quickstart.html">A first
             study</a></li>
           <li><a href="getting_started/field_files.html">Read your
             files</a></li>
           <li><a href="examples/index.html">Examples</a></li></ul></div>
         <div><h3>Understand</h3><ul>
           <li><a href="theory/index.html">Scientific background</a></li>
           <li><a href="glossary.html">Glossary</a></li>
           <li><a href="references.html">References</a></li></ul></div>
         <div><h3>Look up</h3><ul>
           <li><a href="api/index.html">API reference</a></li>
           <li><a href="theory/index.html#theory-methods">Assumptions of
             each method</a></li>
           <li><a href="release_notes/index.html">Release notes</a></li>
           </ul></div>
         <div><h3>Extend</h3><ul>
           <li><a href="user_guide/pipeline.html">Pipelines</a></li>
           <li><a href="user_guide/plugins.html">Plug-ins</a></li>
           <li><a href="development/index.html">Development</a></li>
           </ul></div>
       </div>
       <p class="wx-cite">WATex in your research? Cite Kouadio, Liu and Liu
         (2023), <em>SoftwareX</em>,
         <a href="https://doi.org/10.1016/j.softx.2023.101367">doi:10.1016/j.softx.2023.101367</a>.
         Version 2.0 is in development and can still change.</p>
     </div>
   </section>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   Install <getting_started/index>
   API <api/index>
   User Guide <user_guide/index>
   Examples <examples/index>
   Theory <theory/index>
   Release notes <release_notes/index>
   Development <development/index>
   Glossary <glossary>
   References <references>
