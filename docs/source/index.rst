:html_theme.sidebar_secondary.remove: true

WATex: water exploration in Python
==================================

.. raw:: html

   <div class="wx-home">
   <section class="wx-hero">
     <div class="wx-wrap wx-hero-body">
       <div class="wx-hero-copy">
         <ul class="wx-badges">
           <li>Version 2.3</li>
           <li>Python 3.11+</li>
           <li>Open source, BSD-3</li>
         </ul>
         <p class="wx-hero-title"><em>water</em> exploration in
           Python</p>
         <p class="wx-hero-text">Geophysics, machine learning and
           hydrogeology, from field data to decisions, with their
           uncertainty.</p>
         <div class="wx-start">
         <p class="wx-actions">
           <a class="wx-btn" href="getting_started/quickstart.html">Get
             started <i class="fa-solid fa-arrow-right"
             aria-hidden="true"></i></a>
           <a class="wx-btn wx-btn--plain wx-btn--app"
              href="app/start/install.html#app-install-windows"><img alt=""
              src="_static/sbc/sbc-cube.svg">Download SBC <i
              class="fa-solid fa-download" aria-hidden="true"></i></a>
           <a class="wx-btn wx-btn--plain"
              href="user_guide/index.html"><i class="fa-solid
              fa-book-open" aria-hidden="true"></i> User guide</a>
         </p>
         <div class="wx-install">
           <p class="wx-command"><span aria-hidden="true">$</span>
             <code>pip install <b>watex</b></code>
             <button type="button" data-copy="pip install watex"
                     aria-label="Copy the install command" hidden>Copy</button></p>
         </div>
         </div>
       </div>
       <canvas class="wx-land" aria-hidden="true"></canvas>
       <nav class="wx-path" aria-label="From the survey to the pump">
         <a class="wx-to-line" href="user_guide/resistivity/profiling.html"><i
            class="fa-solid fa-wave-square" aria-hidden="true"></i><b>Measure</b>
            <span>the field</span></a>
         <a class="wx-to-image" href="user_guide/resistivity/ert.html"><i
            class="fa-solid fa-layer-group" aria-hidden="true"></i><b>Image</b>
            <span>the ground</span></a>
         <a class="wx-to-sites" href="user_guide/prediction/exploration.html"><i
            class="fa-solid fa-location-dot" aria-hidden="true"></i><b>Predict</b>
            <span>the best sites</span></a>
         <a class="wx-to-depth" href="user_guide/resistivity/sounding.html"><i
            class="fa-solid fa-ruler-vertical" aria-hidden="true"></i><b>Drill</b>
            <span>to the right depth</span></a>
         <a class="wx-to-map" href="user_guide/hydrogeology/pumping.html"><i
            class="fa-solid fa-faucet-drip" aria-hidden="true"></i><b>Pump</b>
            <span>and test the yield</span></a>
       </nav>
       <ul class="wx-points">
         <li><i class="fa-solid fa-droplet" aria-hidden="true"></i>
           <div><b>From the first survey to the water</b>
           <p>Images, predictions, pumping tests and water quality work
             together.</p></div></li>
         <li><i class="fa-solid fa-repeat" aria-hidden="true"></i>
           <div><b>Learn it once, use it everywhere</b>
           <p>Create, fit, read: every method works like
             scikit-learn.</p></div></li>
         <li><i class="fa-solid fa-bullseye" aria-hidden="true"></i>
           <div><b>Results that say how sure they are</b>
           <p>Depths have intervals, and predictions are tested in new
             areas.</p></div></li>
       </ul>
     </div>
     <button class="wx-still" type="button" hidden>Pause</button>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>All the tools for water and ground studies</h2>
       <div class="wx-tools">
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 62H100V200H0Z"/>
             <path class="wx-t-line" d="M0 62H100M14 62V46M38 62V46M62
               62V46M86 62V46"/>
             <circle class="wx-t-dot" cx="26" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="50" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="74" cy="86" r="5"/>
             <circle class="wx-t-dot" cx="38" cy="112" r="5"/>
             <circle class="wx-t-dot" cx="62" cy="112" r="5"/>
             <circle class="wx-t-mark" cx="50" cy="138" r="7"/>
           </svg>
           <h3>Plan the survey</h3>
           <p class="wx-tool-line">Try a line before the field.</p>
           <p><a href="user_guide/planning/survey_design.html">Simulation</a>
             <a href="user_guide/planning/petrophysics.html">Rock physics</a>
             <a href="user_guide/planning/solvers.html">Solvers</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 120C24 116 34 92 52 98S80 134 100
               124V200H0Z"/>
             <path class="wx-t-line" d="M0 120C24 116 34 92 52 98S80 134 100
               124M66 62V94"/>
             <circle class="wx-t-dot" cx="14" cy="117" r="5"/>
             <circle class="wx-t-dot" cx="40" cy="98" r="5"/>
             <circle class="wx-t-dot" cx="90" cy="126" r="5"/>
             <circle class="wx-t-mark" cx="66" cy="50" r="7"/>
           </svg>
           <h3>Prepare the data</h3>
           <p class="wx-tool-line">Correct and check the readings.</p>
           <p><a href="user_guide/processing/index.html">Processing</a>
             <a href="user_guide/processing/statistics.html">Statistics</a>
             <a href="user_guide/processing/decays.html">Decay curves</a>
             <a href="user_guide/hydrogeology/lab_table.html">Lab tables</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200"
                aria-hidden="true">
             <path class="wx-t-soft" d="M0 62Q30 50 60 60T100 58V200H0Z"/>
             <path class="wx-t-fill" d="M0 112Q24 98 46 110L62 200H0ZM74
               200L58 110Q80 98 100 108V200Z"/>
             <path class="wx-t-line" d="M14 57V42M38 53V38M62 60V44M86
               61V45M14 42Q50 14 86 45"/>
             <path class="wx-t-mark" d="M46 110L58 110 74 200H62Z"/>
           </svg>
           <h3>See the ground</h3>
           <p class="wx-tool-line">Layers, sections and bodies.</p>
           <p><a href="user_guide/resistivity/profiling.html">Profiles</a>
             <a href="user_guide/resistivity/sounding.html">Soundings</a>
             <a href="user_guide/resistivity/ert.html">ERT</a>
             <a href="user_guide/polarization/ip.html">IP</a>
             <a href="user_guide/polarization/sip.html">SIP</a>
             <a href="user_guide/polarization/ssip.html">SSIP</a>
             <a href="user_guide/polarization/self_potential.html">SP</a>
             <a href="user_guide/resistivity/view3d.html">3D views</a>
             <a href="user_guide/resistivity/volume.html">3D inversion</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M20 92L78 18 246 30 190 100Z"/>
             <path class="wx-t-line" d="M66 78Q88 38 130 42T196 70Q160 92
               118 88T66 78ZM96 74Q108 54 132 56T166 70Q140 80 96 74Z"/>
             <circle class="wx-t-dot" cx="62" cy="54" r="5"/>
             <circle class="wx-t-dot" cx="206" cy="46" r="5"/>
             <circle class="wx-t-dot" cx="180" cy="86" r="5"/>
             <path class="wx-t-mark" d="M132 68C122 52 117 46 117 38A15 15 0
               0 1 147 38C147 46 142 52 132 68Z"/>
           </svg>
           <h3>Choose the site</h3>
           <p class="wx-tool-line">Rank the places before you drill.</p>
           <p><a href="user_guide/prediction/learning.html">Machine learning</a>
             <a href="user_guide/prediction/uncertainty.html">Uncertainty</a>
             <a href="user_guide/prediction/exploration.html">Ranked sites</a>
             <a href="user_guide/resistivity/anomalies.html">Unusual zones</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200" aria-hidden="true">
             <path class="wx-t-soft" d="M0 56H100V200H0Z"/>
             <path class="wx-t-fill" d="M0 104H36V148H0ZM64 104H100V148H64Z"/>
             <path class="wx-t-line" d="M0 56H100M0 104H36M64 104H100M0
               148H36M64 148H100M36 40V200M64 40V200"/>
             <path class="wx-t-mark" d="M44 108H56V114H44ZM44 122H56V128H44ZM44
               136H56V142H44Z"/>
           </svg>
           <h3>Read the boreholes</h3>
           <p class="wx-tool-line">Tables, logs and screens.</p>
           <p><a href="user_guide/boreholes/tables.html">Tables</a>
             <a href="user_guide/boreholes/water.html">Water wells</a>
             <a href="user_guide/boreholes/ore.html">Ore</a>
             <a href="user_guide/boreholes/quarry.html">Rock cores</a>
             <a href="user_guide/resistivity/ert_electrodes_in_boreholes.html">Electrodes inside</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 24H260V110H0Z"/>
             <path class="wx-t-fill" d="M0 48C70 50 112 60 124 92H136C148 60
               190 50 260 48V110H0Z"/>
             <path class="wx-t-line" d="M0 48C70 50 112 60 124 92M136 92C148
               60 190 50 260 48"/>
             <path class="wx-t-mark" d="M124 8H136V104H124Z"/>
           </svg>
           <h3>Manage the water</h3>
           <p class="wx-tool-line">From the test to the village.</p>
           <p><a href="user_guide/hydrogeology/pumping.html">Pumping tests</a>
             <a href="user_guide/hydrogeology/pumping.html#long-term-yield">Safe yield</a>
             <a href="user_guide/hydrogeology/permeability.html">Permeability</a>
             <a href="user_guide/hydrogeology/water_quality.html">Quality</a>
             <a href="user_guide/hydrogeology/sea_mixing.html">Sea water</a>
             <a href="user_guide/hydrogeology/water_trend.html">Trends</a>
             <a href="user_guide/hydrogeology/supply.html">Supply</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 260 110" aria-hidden="true">
             <path class="wx-t-soft" d="M0 0H260V110H0Z"/>
             <path class="wx-t-fill" d="M112 0C100 34 176 44 150 74 138 90
               120 98 116 110H196C200 92 214 84 214 64 214 36 140 26 146
               0Z"/>
             <path class="wx-t-line" d="M30 8C52 34 84 36 128 38M246 20C226
               40 220 42 200 44"/>
             <circle class="wx-t-mark" cx="142" cy="94" r="6"/>
           </svg>
           <h3>Follow the rivers</h3>
           <p class="wx-tool-line">What the water carries.</p>
           <p><a href="user_guide/rivers/suspended_matter.html">Suspended matter</a>
             <a href="user_guide/rivers/contaminants.html">Contaminants</a>
             <a href="user_guide/rivers/budget.html">Budget</a>
             <a href="user_guide/rivers/rating_curve.html">Rating curves</a>
             <a href="user_guide/rivers/missing_data.html">Missing data</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200" aria-hidden="true">
             <path class="wx-t-soft" d="M0 150L34 78H66L100 150V200H0Z"/>
             <path class="wx-t-fill" d="M0 96H26L0 150Z"/>
             <path class="wx-t-line" d="M0 150L34 78H66L100 150"/>
             <circle class="wx-t-dot" cx="38" cy="116" r="5"/>
             <circle class="wx-t-dot" cx="54" cy="126" r="6"/>
             <circle class="wx-t-mark" cx="72" cy="138" r="8"/>
           </svg>
           <h3>Watch a site</h3>
           <p class="wx-tool-line">Dams and landfills over time.</p>
           <p><a href="user_guide/resistivity/monitoring.html">Time-lapse</a>
             <a href="user_guide/resistivity/monitoring_alarms.html">Alarms</a>
             <a href="user_guide/resistivity/monitoring_landfill.html">Landfills</a>
             <a href="user_guide/polarization/target.html">Leachate</a>
             <a href="user_guide/polarization/water_content.html">Water content</a></p>
         </article>
         <article class="wx-tool">
           <svg preserveAspectRatio="xMidYMid slice" viewBox="0 0 100 200" aria-hidden="true">
             <path class="wx-t-soft" d="M0 40H30V70H58V100H100V200H0Z"/>
             <path class="wx-t-fill" d="M12 118L34 90 60 112 88 120 80 156
               30 154Z"/>
             <path class="wx-t-line" d="M0 40H30V70H58V100H100M12 118L34 90
               60 112 88 120 80 156 30 154Z"/>
             <circle class="wx-t-mark" cx="48" cy="130" r="7"/>
           </svg>
           <h3>Estimate the rock</h3>
           <p class="wx-tool-line">Its volume and its grade.</p>
           <p><a href="user_guide/resistivity/quarry.html">Quarries</a>
             <a href="user_guide/resistivity/blasting.html">Blasting</a>
             <a href="user_guide/polarization/ip_ore.html">Ore targets</a>
             <a href="user_guide/polarization/ore_grade.html">Tonnes and grade</a></p>
         </article>
       </div>
       <p class="wx-tools-end"><b>Work your way:</b>
         <a href="user_guide/automation/pipeline.html">Pipelines</a>
         <a href="user_guide/automation/plugins.html">Plug-ins</a>
         <a href="cli/index.html">Terminal</a>
         <a href="app/index.html">SBC, without code</a>
         <a href="api/index.html">API</a></p>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>From the field to the borehole</h2>
       <p class="wx-lead">One village, money for one borehole. The ground is
         simulated, and WATex computes each step.</p>
       <div class="wx-story">
         <div class="wx-steps" role="tablist" aria-label="From the field to the borehole">
           <button class="wx-step" type="button" role="tab" id="step-profile"
                   aria-controls="scene-profile"><b>1</b>
             <span>Profile</span> <small>ERP</small>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-section"
                   aria-controls="scene-section"><b>2</b>
             <span>Section</span> <small>ERT</small>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-polarization"
                   aria-controls="scene-polarization"><b>3</b>
             <span>Polarization</span> <small>IP</small>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-borehole"
                   aria-controls="scene-borehole"><b>4</b>
             <span>Borehole</span> <small>Drilling</small>
             <i class="wx-progress"></i></button>
           <button class="wx-step" type="button" role="tab" id="step-pumping"
                   aria-controls="scene-pumping"><b>5</b>
             <span>Pumping test</span> <small>Flow</small>
             <i class="wx-progress"></i></button>
         </div>
         <div class="wx-stage">
           <div class="wx-scene" role="tabpanel" id="scene-profile"
                aria-labelledby="step-profile">
             <figure>

.. raw:: html
   :file: _static/home/story-profile.svg

.. raw:: html

             <figcaption>Simulated village, <a href="user_guide/resistivity/profiling.html"><code>ResistivityProfiling</code></a></figcaption></figure>
             <div class="wx-sheet">
               <h3>Where should the village drill?</h3>
               <dl class="wx-facts">
                 <div><dt>14</dt><dd>stations, one every 10 m</dd></div>
                 <div><dt>102 ohm.m</dt><dd>at 70 m, the lowest value</dd></div>
               </dl>
               <div class="wx-decision"><span>Decision</span>
                 <p class="wx-late" style="animation-delay:2.8s">Look under 70 m before drilling.</p></div>
               <dl class="wx-places-now">
                 <div class="is-open"><dt>70 m</dt><dd class="wx-late" style="animation-delay:2.8s">Candidate</dd></div>
                 <div class="is-none"><dt>160 m</dt><dd class="wx-late" style="animation-delay:2.8s">Not noticed</dd></div>
               </dl>
             </div>
           </div>
           <div class="wx-scene" role="tabpanel" id="scene-section"
                aria-labelledby="step-section">
             <figure>

.. raw:: html
   :file: _static/home/story-section.svg

.. raw:: html

             <figcaption>Same line, <a href="user_guide/resistivity/ert.html"><code>ERT</code></a></figcaption></figure>
             <div class="wx-sheet">
               <h3>What is under the line?</h3>
               <dl class="wx-facts">
                 <div><dt>666</dt><dd>measurements, fitted to 3%</dd></div>
                 <div><dt>2</dt><dd>conductive zones in the hard rock</dd></div>
               </dl>
               <div class="wx-decision"><span>Decision</span>
                 <p class="wx-late" style="animation-delay:5s">Two candidates. Do not drill yet.</p></div>
               <dl class="wx-places-now">
                 <div class="is-open"><dt>70 m</dt><dd class="wx-late" style="animation-delay:5s">Candidate</dd></div>
                 <div class="is-open"><dt>160 m</dt><dd class="wx-late" style="animation-delay:5s">Candidate</dd></div>
               </dl>
             </div>
           </div>
           <div class="wx-scene" role="tabpanel" id="scene-polarization"
                aria-labelledby="step-polarization">
             <figure>

.. raw:: html
   :file: _static/home/story-polarization.svg

.. raw:: html

             <figcaption>Same line, <a href="user_guide/polarization/ip.html"><code>IP</code></a></figcaption></figure>
             <div class="wx-sheet">
               <h3>Is it water or clay?</h3>
               <dl class="wx-facts">
                 <div><dt>55 mV/V</dt><dd>at 70 m: clay stores charges</dd></div>
                 <div><dt>7 mV/V</dt><dd>at 160 m, as in the solid rock</dd></div>
               </dl>
               <div class="wx-decision"><span>Decision</span>
                 <p class="wx-late" style="animation-delay:3.8s">Reject 70 m. Drill at 160 m.</p></div>
               <dl class="wx-places-now">
                 <div class="is-no"><dt>70 m</dt><dd class="wx-late" style="animation-delay:3.8s">Rejected, clay</dd></div>
                 <div class="is-yes"><dt>160 m</dt><dd class="wx-late" style="animation-delay:3.8s">Selected</dd></div>
               </dl>
             </div>
           </div>
           <div class="wx-scene" role="tabpanel" id="scene-borehole"
                aria-labelledby="step-borehole">
             <figure>

.. raw:: html
   :file: _static/home/story-borehole.svg

.. raw:: html

             <figcaption>Dashed: the true ground of the simulation</figcaption></figure>
             <div class="wx-sheet">
               <h3>Was it the right place?</h3>
               <dl class="wx-facts">
                 <div><dt>20 to 60 m</dt><dd>fractured rock, in the true ground</dd></div>
                 <div><dt>45 m</dt><dd>drilled, the water rises to 10 m</dd></div>
               </dl>
               <div class="wx-decision"><span>Decision</span>
                 <p class="wx-late" style="animation-delay:3.6s">Keep the borehole. Test its flow.</p></div>
               <dl class="wx-places-now">
                 <div class="is-no"><dt>70 m</dt><dd class="wx-late" style="animation-delay:3.6s">Clay, confirmed</dd></div>
                 <div class="is-yes"><dt>160 m</dt><dd class="wx-late" style="animation-delay:3.6s">Water</dd></div>
               </dl>
             </div>
           </div>
           <div class="wx-scene" role="tabpanel" id="scene-pumping"
                aria-labelledby="step-pumping">
             <figure>

.. raw:: html
   :file: _static/home/story-pumping.svg

.. raw:: html

             <figcaption>Simulated test of two days, <a href="user_guide/hydrogeology/pumping.html"><code>PumpingTest</code></a></figcaption></figure>
             <div class="wx-sheet">
               <h3>How much can it give?</h3>
               <dl class="wx-facts">
                 <div><dt>7 days</dt><dd>at 6 m³/h, then the pump is dry</dd></div>
                 <div><dt>10 years</dt><dd>at 4.4 m³/h</dd></div>
               </dl>
               <div class="wx-decision"><span>Decision</span>
                 <p class="wx-late" style="animation-delay:4.8s">Set the pump at 25 m, for 4.4 m³/h.</p></div>
               <dl class="wx-places-now">
                 <div class="is-no"><dt>70 m</dt><dd class="wx-late" style="animation-delay:4.8s">Clay, confirmed</dd></div>
                 <div class="is-yes"><dt>160 m</dt><dd class="wx-late" style="animation-delay:4.8s">4.4 m³/h</dd></div>
               </dl>
             </div>
           </div>
         </div>
         <p class="wx-story-end"><a class="wx-more" href="app/start/study.html">Read the whole study
           <i class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
           <button class="wx-pause" type="button" hidden>Pause</button></p>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>Methods Gallery</h2>
       <p class="wx-lead">Twenty plots computed by WATex, twelve of them from field
         measurements. Choose one to see how it is made.</p>
       <div class="wx-shows">
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-profile.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Choose a station"></button>
           <h3><a href="user_guide/resistivity/profiling_interpretation.html">Choose a station</a>
             <span class="wx-real">Field data</span></h3>
           <p>Measured at Gbalo. The lowest value is on a waste site, so WATex takes the next one.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-sounding.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Find the layers"></button>
           <h3><a href="user_guide/resistivity/sounding.html">Find the layers</a>
             <span class="wx-real">Field data</span></h3>
           <p>Measured at Boundiali. The rock comes with its interval.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-hills.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Climb the hills"></button>
           <h3><a href="user_guide/resistivity/ert_real_hills.html">Climb the hills</a>
             <span class="wx-real">Field data</span></h3>
           <p>San Ramón fault, Chile. A line of 940 m with its topography. Data: <a href="https://doi.org/10.5281/zenodo.3784833">Yáñez et al., 2020</a>.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-probe.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Check with a probe"></button>
           <h3><a href="user_guide/resistivity/real_boreholes.html">Check with a probe</a>
             <span class="wx-real">Field data</span></h3>
           <p>Belgium. The range of WATex in blue, a probe in the ground in orange. Data: <a href="https://doi.org/10.5281/zenodo.20792093">Vrancken et al., 2026</a>.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-volume.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Map the depths"></button>
           <h3><a href="user_guide/resistivity/volume_res3dinv.html">Map the depths</a>
             <span class="wx-real">Field data</span></h3>
           <p>New Mexico, USA. 2276 measurements in one 3D inversion. Data: <a href="https://doi.org/10.5281/zenodo.20349858">Yuan and Yin, 2026</a>.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-survey.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Try a survey first"></button>
           <h3><a href="user_guide/planning/survey_design.html">Try a survey first</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated ground. The line sees the zone before you go to the field.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-cleaning.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Clean a bad line"></button>
           <h3><a href="user_guide/processing/lines.html">Clean a bad line</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated line. Most of the false bodies go away with the bad electrode.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-frequencies.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Change the frequency"></button>
           <h3><a href="user_guide/polarization/sip.html">Change the frequency</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated ground. Each zone answers at its own frequency.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-landfill.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: See the waste"></button>
           <h3><a href="user_guide/polarization/water_content.html">See the waste</a>
             <span class="wx-real">Field data</span></h3>
           <p>Heferlbach, Austria. The waste conducts, under a resistive cover. Three pits reached its bottom. Data: <a href="https://doi.org/10.5281/zenodo.5788393">Steiner et al., 2022</a>.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-leak.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Locate a leak"></button>
           <h3><a href="examples/leak_of_a_dam.html">Locate a leak</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated dam. The voltage tells the leak from the repair.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-log.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Read a borehole"></button>
           <h3><a href="user_guide/boreholes/tables.html">Read a borehole</a>
             <span class="wx-real">Field data</span></h3>
           <p>Hongliu mine, China. The coal shows on both logs.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-ore.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Aim at the ore"></button>
           <h3><a href="user_guide/tutorials/ore/model.html">Aim at the ore</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated deposit. The borehole meets the ore where the model said.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-map.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Rank the villages"></button>
           <h3><a href="examples/map_of_sites.html">Rank the villages</a>
             <span class="wx-real">Field data</span></h3>
           <p>Boreholes of Bagoue. A model gives the order of fifty new sites.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-predictions.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Check the predictions"></button>
           <h3><a href="user_guide/prediction/uncertainty.html">Check the predictions</a>
             <span class="wx-real">Field data</span></h3>
           <p>Boreholes of Bagoue. The dots are the real flows.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-waters.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Compare the waters"></button>
           <h3><a href="user_guide/hydrogeology/water_quality.html">Compare the waters</a>
             <span class="wx-made">Example</span></h3>
           <p>Four example analyses. Each water finds its place.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-reserve.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Estimate the reserve"></button>
           <h3><a href="examples/volume_of_water.html">Estimate the reserve</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated valley. The section gives a volume, with its range.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-river.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Weigh the river"></button>
           <h3><a href="user_guide/tutorials/mara/index.html">Weigh the river</a>
             <span class="wx-real">Field data</span></h3>
           <p>Mara River, in Kenya. Ten weeks move 40,000 tonnes of soil.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-salt.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Follow the salt"></button>
           <h3><a href="examples/salt_near_a_borehole.html">Follow the salt</a>
             <span class="wx-made">Simulated</span></h3>
           <p>Simulated years. The front moves, and the date follows.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-watch.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Watch for a leak"></button>
           <h3><a href="user_guide/resistivity/monitoring_alarms.html">Watch for a leak</a>
             <span class="wx-real">Field data</span></h3>
           <p>Rochefort, Belgium. Nearly two real years give no alarm. A leak added to them does. Data: <a href="https://doi.org/10.5281/zenodo.1158631">Watlet et al., 2018</a>.</p></article>
         <article class="wx-show">

.. raw:: html
   :file: _static/home/gallery-blast.svg

.. raw:: html

           <button class="wx-play" type="button" hidden
                   aria-label="Play: Limit a blast"></button>
           <h3><a href="user_guide/resistivity/blasting.html">Limit a blast</a>
             <span class="wx-real">Field data</span></h3>
           <p>Fourteen blasts measured in India. They give the charge that keeps the houses safe.</p></article>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>Proven in the field</h2>
       <p class="wx-lead">Four real places. First the answer of WATex, then what the
         ground or a published study showed.</p>
       <div class="wx-proofs">
       <div class="wx-proof-tabs" role="tablist" aria-label="Places" hidden>
         <button class="wx-proof-tab" type="button" role="tab"
                 id="tab-chaling" aria-controls="proof-chaling"><b>25 m</b>
           <span>from the proposed point to the torn membrane</span> <i>Chaling, China</i></button>
         <button class="wx-proof-tab" type="button" role="tab"
                 id="tab-bagoue" aria-controls="proof-bagoue"><b>8 of 10</b>
           <span>hidden boreholes in the right class</span> <i>Bagoue, Côte d'Ivoire</i></button>
         <button class="wx-proof-tab" type="button" role="tab"
                 id="tab-baohuashan" aria-controls="proof-baohuashan"><b>63%</b>
           <span>of the ground beside the copper is polarized, 27% elsewhere</span> <i>Baohuashan, China</i></button>
         <button class="wx-proof-tab" type="button" role="tab"
                 id="tab-mara" aria-controls="proof-mara"><b>2/3</b>
           <span>of the soil comes from the dry grassland</span> <i>Mara River, Kenya</i></button>
       </div>
       <article class="wx-proof" role="tabpanel" id="proof-chaling"
                aria-labelledby="tab-chaling">
         <figure>
           <div class="wx-proof-steps" role="group" aria-label="Picture" hidden>
             <button type="button"><b>1</b> WATex</button>
             <button type="button"><b>2</b> Digging</button>
             <button type="button"><b>3</b> In 3D</button>
           </div>
           <div class="wx-proof-views">
             <img src="_static/home/place-chaling.webp" width="1360" height="880"
                  loading="lazy" alt="Section of the unusual ground under a valley, with the point that the study proposed.">
             <img src="_static/home/place-chaling-check.webp" width="1360" height="880"
                  loading="lazy" alt="The same section, with the torn membrane between two blue zones.">
             <img src="_static/home/place-chaling-3d.webp" width="1360" height="880"
                  loading="lazy" alt="Twelve resistivity sections at their places in a valley, and the volume between them.">
           </div>
           <figcaption>
             <span>Line G2010, drawn by WATex with <a href="user_guide/resistivity/anomalies.html">MADF</a>. Blue is unusual, gray is usual</span>
             <span>The membrane was torn 15 m deep, about 25 m from the proposed point</span>
             <span>Twelve lines with the hills, joined in one model. Blue is the wet waste</span>
           </figcaption>
         </figure>
         <div class="wx-proof-text">
           <h3>A leak under a landfill</h3>
           <p>Three detectors of machine learning look for what is unusual under the landfill. Digging then found the torn membrane, between the two largest zones.</p>
           <p class="wx-proof-end"><a href="user_guide/tutorials/chaling/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Liu et al., 2024</span></p>
         </div>
       </article>
       <article class="wx-proof" role="tabpanel" id="proof-bagoue"
                aria-labelledby="tab-bagoue">
         <figure>
           <div class="wx-proof-steps" role="group" aria-label="Picture" hidden>
             <button type="button"><b>1</b> WATex</button>
             <button type="button"><b>2</b> Boreholes</button>
           </div>
           <div class="wx-proof-views">
             <img src="_static/home/place-bagoue.webp" width="1360" height="880"
                  loading="lazy" alt="431 circles, one for each borehole, in two groups: less or more than 1 m³ per hour.">
             <img src="_static/home/place-bagoue-check.webp" width="1360" height="880"
                  loading="lazy" alt="The same circles. The 87 wrong answers are empty.">
           </div>
           <figcaption>
             <span>Each circle is a borehole that the model did not see: under or over 1 m³ per hour</span>
             <span>The flow measured in the boreholes agrees with 344 answers of 431</span>
           </figcaption>
         </figure>
         <div class="wx-proof-text">
           <h3>The flow before the drilling</h3>
           <p>Half of the boreholes of this region give too little water. A model learns from them, with only what is measured before the drilling.</p>
           <p class="wx-proof-end"><a href="user_guide/tutorials/bagoue/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Kouadio et al., 2022</span></p>
         </div>
       </article>
       <article class="wx-proof" role="tabpanel" id="proof-baohuashan"
                aria-labelledby="tab-baohuashan">
         <figure>
           <div class="wx-proof-steps" role="group" aria-label="Picture" hidden>
             <button type="button"><b>1</b> WATex</button>
             <button type="button"><b>2</b> Boreholes</button>
             <button type="button"><b>3</b> Paper</button>
           </div>
           <div class="wx-proof-views">
             <img src="_static/home/place-baohuashan.webp" width="1360" height="880"
                  loading="lazy" alt="Section of the polarization under the hills.">
             <img src="_static/home/place-baohuashan-check.webp" width="1360" height="880"
                  loading="lazy" alt="The same section, with two boreholes and their copper.">
             <img src="_static/home/paper-baohuashan.webp" width="1657" height="1432"
                  loading="lazy" alt="Figure of the paper: the rocks and the bodies of copper and molybdenum ore along three boreholes.">
           </div>
           <figcaption>
             <span>Drawn by WATex from the data of the paper. Red is strongly polarized</span>
             <span>Green is the copper that two boreholes found</span>
             <span>Figure 14 of <a href="https://doi.org/10.1016/j.oregeorev.2026.107690">Kouabena et al., 2026</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Red is the rich copper ore</span>
           </figcaption>
         </figure>
         <div class="wx-proof-text">
           <h3>Copper under the hills</h3>
           <p>The ore conducts no better than the rock around it, so resistivity misses it. But its small grains of sulfide polarize the rock.</p>
           <p class="wx-proof-end"><a href="user_guide/tutorials/ssip/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Kouabena et al., 2026</span></p>
         </div>
       </article>
       <article class="wx-proof" role="tabpanel" id="proof-mara"
                aria-labelledby="tab-mara">
         <figure>
           <div class="wx-proof-steps" role="group" aria-label="Picture" hidden>
             <button type="button"><b>1</b> WATex</button>
             <button type="button"><b>2</b> Paper</button>
           </div>
           <div class="wx-proof-views">
             <img src="_static/home/place-mara.webp" width="1360" height="880"
                  loading="lazy" alt="Suspended matter at two bridges: higher after the grassland than after the forest.">
             <img src="_static/home/paper-mara.webp" width="1578" height="1133"
                  loading="lazy" alt="Figure of the paper: the soil carried each month at two bridges, Emarti after the forest and NMB after the grassland. NMB is higher in almost every month.">
           </div>
           <figcaption>
             <span>Drawn by WATex from the data of the paper</span>
             <span>Figure 7 of <a href="https://doi.org/10.1371/journal.pone.0192828">Dutton et al., 2018</a>, <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Emarti is after the forest, NMB after the grassland</span>
           </figcaption>
         </figure>
         <div class="wx-proof-text">
           <h3>Where the soil comes from</h3>
           <p>The forest upstream was the suspect. Two bridges, with a sensor each, tell another story, and the published study gives the same shares.</p>
           <p class="wx-proof-end"><a href="user_guide/tutorials/mara/index.html">Read the study <i
              class="fa-solid fa-arrow-right" aria-hidden="true"></i></a>
             <span>Field data: Dutton et al., 2018</span></p>
         </div>
       </article>
       </div>
     </div>
   </section>

   <section class="wx-band">
     <div class="wx-wrap">
       <h2>See it in ten lines</h2>
       <p class="wx-lead">Hide a fracture in the rock, measure it, and find
         it again. Copy the code: it needs no file.</p>
       <div class="wx-short">
         <div class="wx-short-code">

.. raw:: html
   :file: _static/home/short-code.html

.. raw:: html

         </div>
         <figure class="wx-short-figure">
           <img src="_static/home/short-code.webp" width="1320" height="660"
                loading="lazy" alt="The section of the ten lines: the
                fracture is the blue zone between 70 and 85 m.">
           <figcaption>The fracture comes back at its place, from 70 to
             85 m.</figcaption>
         </figure>
         <p class="wx-short-own"><b>With your own line, two are enough:</b>
           <code>import watex as wx</code>
           <code>wx.ERT().fit("line.dat").plot("section")</code>
           <a href="getting_started/field_files.html">Files that WATex
             reads</a></p>
       </div>
     </div>
   </section>

   <section class="wx-band wx-band--wash">
     <div class="wx-wrap">
       <h2>Who uses WATex</h2>
       <p class="wx-lead">Born in a university in China, at work today for
         the water of Africa.</p>
       <ol class="wx-users">
         <li><a class="wx-flip" href="https://www.zju.edu.cn"
           aria-label="Zhejiang University. 2022: The first WATex"><span class="wx-flip-card">
           <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/zju.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>2022</small> The first WATex</span>
     </span></a>
     <a class="wx-user-name" href="https://www.zju.edu.cn">Zhejiang University</a>
     <span class="wx-user-where">Hangzhou, China</span></li>
     <li><a class="wx-flip" href="https://www.csu.edu.cn"
       aria-label="Central South University. 2023: WATex grows"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/csu.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>2023</small> WATex grows</span>
     </span></a>
     <a class="wx-user-name" href="https://www.csu.edu.cn">Central South University</a>
     <span class="wx-user-where">Changsha, China</span></li>
     <li><a class="wx-flip" href="https://univ-fhb.edu.ci/"
       aria-label="Université Félix Houphouët-Boigny. Since 2024: WATex comes to Africa"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/ufhb.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>Since 2024</small> WATex comes to Africa</span>
     </span></a>
     <a class="wx-user-name" href="https://univ-fhb.edu.ci/">Université Félix Houphouët-Boigny</a>
     <span class="wx-user-where">Abidjan, Côte d'Ivoire</span></li>
     <li><a class="wx-flip" href="https://inphb.edu.ci/"
       aria-label="INP-HB. Today: WATex 2 is here"><span class="wx-flip-card">
       <span class="wx-flip-front">

.. raw:: html
   :file: _static/home/logos/inphb.svg

.. raw:: html

   </span>
     <span class="wx-flip-back"><small>Today</small> WATex 2 is here</span>
     </span></a>
     <a class="wx-user-name" href="https://inphb.edu.ci/">INP-HB</a>
     <span class="wx-user-where">Yamoussoukro, Côte d'Ivoire</span></li>
   </ol>
       <div class="wx-uses">
         <article class="wx-use">
           <a class="wx-use-logo" href="https://www.water4all-africa.org/"><img
              src="_static/home/logos/water4all.svg" loading="lazy"
              alt="WATER4ALL-Africa"></a>
           <p>An open platform for the water points of Africa. WATex supports
             it, and its project <a
             href="https://www.water4all-africa.org/en/projects/anticip-eau-ci">ANTICIP-EAU-CI</a>
             in Côte d'Ivoire.
             <a href="user_guide/hydrogeology/water4all.html">See how they
             work together</a></p>
         </article>
         <section class="wx-papers" aria-label="Published research">
           <div class="wx-papers-head">
             <h3>Published research</h3>
             <button type="button" data-paper="-1" hidden
                     aria-label="Previous paper"><i
               class="fa-solid fa-chevron-left"
               aria-hidden="true"></i></button>
             <button type="button" data-paper="0" hidden
                     aria-label="Stop the papers"><i
               class="fa-solid fa-pause" aria-hidden="true"></i></button>
             <button type="button" data-paper="1" hidden
                     aria-label="Next paper"><i
               class="fa-solid fa-chevron-right"
               aria-hidden="true"></i></button>
           </div>
           <div class="wx-papers-window"><ul class="wx-papers-row">
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2026</b> <em>Natural Resources Research</em></p>
               <h4><a href="https://doi.org/10.1007/s11053-026-10803-y">Lead and zinc, confirmed by drilling</a></h4>
               <p class="wx-paper-who">Ahmad et al.</p>
               <p>Audio-magnetotellurics at the Shanshulin mine, in
               Guizhou, China. WATex helped to check the field data.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2025</b> <em>Ore Geology Reviews</em></p>
               <h4><a href="https://doi.org/10.1016/j.oregeorev.2025.106798">Deep copper and molybdenum</a></h4>
               <p class="wx-paper-who">Kouabena et al.</p>
               <p>A deposit too deep to be seen from the surface. WATex
               processed the electromagnetic data.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2024</b> <em>Geophysics</em></p>
               <h4><a href="https://doi.org/10.1190/geo2023-0332.1">Dirty water around a mine</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>Where does the water of the Huayuan mine, in China, go?
               WATex drew the phase tensors.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2024</b> <em>Earth Science Informatics</em></p>
               <h4><a href="https://doi.org/10.1007/s12145-024-01236-3">Groups that help a prediction</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>K-Means finds groups in the data, and they make the
               prediction better. The method is in WATex.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2023</b> <em>Water Resources Management</em></p>
               <h4><a href="https://doi.org/10.1007/s11269-023-03562-5">Many models, one better flow</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>Several models vote for the flow of a borehole. WATex
               lets anyone do it again.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2023</b> <em>SoftwareX</em></p>
               <h4><a href="https://doi.org/10.1016/j.softx.2023.101367">WATex, the software</a></h4>
               <p class="wx-paper-who">Kouadio, Liu and Liu</p>
               <p>The paper that describes WATex. This is the one to
               cite.</p>
             </li>
             <li class="wx-paper-card">
               <p class="wx-paper-when"><b>2022</b> <em>Water Resources Research</em></p>
               <h4><a href="https://doi.org/10.1029/2021WR031623">The flow, before the drilling</a></h4>
               <p class="wx-paper-who">Kouadio et al.</p>
               <p>The study that began WATex: the class of flow of the
               boreholes of Bagoue, from the resistivity.</p>
             </li>
           </ul></div>
           <p class="wx-papers-more"><a
             href="resources/publications.html">All the papers</a>
             <a href="resources/references.html">Cite WATex</a></p>
         </section>
       </div>
     </div>
   </section>

   <dialog class="wx-tale" aria-label="The story of WATex">

.. raw:: html
   :file: _static/home/story.html

.. raw:: html

   <button class="wx-tale-close" type="button"
             aria-label="Close the story"><i class="fa-solid fa-xmark"
             aria-hidden="true"></i></button>
     <nav class="wx-tale-nav" aria-label="Chapters">
       <button type="button" data-step="-1"><i
         class="fa-solid fa-chevron-left" aria-hidden="true"></i>
         <span>Previous chapter</span></button>
       <span class="wx-tale-place" aria-live="polite"></span>
       <button type="button" data-step="1"><span>Next chapter</span> <i
         class="fa-solid fa-chevron-right" aria-hidden="true"></i></button>
     </nav>
   </dialog>

   <section class="wx-band">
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
           <li><a href="resources/glossary.html">Glossary</a></li>
           <li><a href="resources/references.html">References</a></li></ul></div>
         <div><h3>Look up</h3><ul>
           <li><a href="faq.html">Frequently asked questions</a></li>
           <li><a href="api/index.html">API reference</a></li>
           <li><a href="theory/methods.html">Assumptions of
             each method</a></li>
           <li><a href="release_notes/index.html">Release notes</a></li>
           <li><a href="release_notes/changelog.html">Changelog</a></li>
           </ul></div>
         <div><h3>Extend</h3><ul>
           <li><a href="user_guide/automation/pipeline.html">Pipelines</a></li>
           <li><a href="user_guide/automation/plugins.html">Plug-ins</a></li>
           <li><a href="development/index.html">Development</a></li>
           </ul></div>
       </div>
       <p class="wx-tale-link"><a href="story.html" data-tale-open>The
         story of WATex</a></p>
     </div>
   </section>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   Install <install/index>
   API <api/index>
   User Guide <user_guide/index>
   Examples <examples/index>
   CLI <cli/index>
   SBC <app/index>
   Theory <theory/index>
   Development <development/index>
   Release notes <release_notes/index>
   Resources <resources/index>
   FAQ <faq>
