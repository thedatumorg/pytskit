pytskit
=======

.. raw:: html

   <section class="tk-hero">
     <svg class="tk-hero-wave" viewBox="0 0 1200 220" preserveAspectRatio="none" aria-hidden="true">
       <path d="M0,150 C60,150 80,90 120,95 C160,100 170,175 220,170 C270,165 280,40 330,45 C380,50 390,160 450,150 C510,140 520,110 570,115 C620,120 640,190 690,180 C740,170 750,60 800,70 C850,80 870,150 920,140 C970,130 990,30 1040,40 C1090,50 1110,140 1200,120" />
       <path class="tk-wave-2" d="M0,185 C80,180 120,140 180,150 C240,160 260,200 320,195 C380,190 400,120 470,130 C540,140 560,195 630,190 C700,185 720,135 790,140 C860,145 880,200 950,190 C1020,180 1050,150 1120,160 C1160,165 1180,175 1200,170" />
     </svg>
     <img class="tk-hero-mark dark-light" src="_static/pytskit-mark.png" alt="">
     <p class="tk-wordmark">pytskit</p>
     <p class="tk-tagline">A Comprehensive Time Series Toolkit</p>
     <p class="tk-lead">Classification, clustering, anomaly detection, forecasting, transformation
     and distance measures in one library: <b>272 algorithms</b>, from classical statistics to foundation
     models, behind a single scikit-learn style API.</p>
     <div class="tk-install">
       <span><i>$</i> pip install pytskit</span>
     </div>
     <div class="tk-actions">
       <a class="tk-btn tk-btn-primary" href="installation.html">Get started</a>
       <a class="tk-btn" href="user_guide/index.html">User guide</a>
       <a class="tk-btn" href="api/index.html">API reference</a>
     </div>
   </section>

   <div class="tk-mix" aria-label="272 algorithms by task">
     <div class="tk-mix-head"><b>272</b> algorithms and 24 transforms across six core tasks</div>
     <div class="tk-mix-bar">
       <a href="#task-classification" style="flex:55" class="tk-c-cls" title="Classification: 55"></a>
       <a href="#task-clustering" style="flex:33" class="tk-c-clu" title="Clustering: 33"></a>
       <a href="#task-anomaly" style="flex:39" class="tk-c-ad" title="Anomaly detection: 39"></a>
       <a href="#task-forecasting" style="flex:93" class="tk-c-fc" title="Forecasting: 93"></a>
       <a href="#task-distance" style="flex:52" class="tk-c-dist" title="Distance measures: 52"></a>
     </div>
     <div class="tk-mix-legend">
       <span class="tk-c-cls">Classification 55</span>
       <span class="tk-c-clu">Clustering 33</span>
       <span class="tk-c-ad">Anomaly detection 39</span>
       <span class="tk-c-fc">Forecasting 93</span>
       <span class="tk-c-dist">Distance 52</span>
       <span class="tk-c-tr">+ 24 transforms</span>
     </div>
     <p class="tk-mix-note">Some models need external code because of their licence, see
     <a href="availability.html">model availability</a>.</p>
   </div>

Tasks
-----

.. raw:: html

   <div class="tk-tasks">

     <div class="tk-task tk-c-cls" id="task-classification">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <path class="a" d="M2,30 C14,30 16,8 28,10 C40,12 42,30 54,26 C66,22 70,8 78,8"/>
         <path class="b" d="M2,14 C12,8 20,30 32,28 C44,26 48,14 58,18 C68,22 72,32 78,30"/>
       </svg>
       <h3>Classification</h3>
       <p class="tk-n">55 <small>algorithms</small></p>
       <p>Assign a label to each series with distance, shapelet, kernel, interval, dictionary and deep models.</p>
       <p class="tk-chips"><span>35 statistical</span><span>18 neural</span><span>2 foundation</span></p>
       <p class="tk-links"><a href="user_guide/classification.html">Guide</a><a href="api/classification.html">API</a></p>
     </div>

     <div class="tk-task tk-c-clu" id="task-clustering">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <circle class="f" cx="14" cy="14" r="3"/><circle class="f" cx="22" cy="10" r="3"/><circle class="f" cx="20" cy="20" r="3"/><circle class="f" cx="10" cy="22" r="3"/>
         <circle class="g" cx="56" cy="26" r="3"/><circle class="g" cx="66" cy="22" r="3"/><circle class="g" cx="62" cy="32" r="3"/><circle class="g" cx="70" cy="30" r="3"/>
         <ellipse class="a" cx="16" cy="16" rx="13" ry="12"/><ellipse class="b" cx="63" cy="27" rx="13" ry="11"/>
       </svg>
       <h3>Clustering</h3>
       <p class="tk-n">33 <small>algorithms</small></p>
       <p>Group similar series without labels using distance-based, deep and foundation-model methods.</p>
       <p class="tk-chips"><span>21 statistical</span><span>9 neural</span><span>3 foundation</span></p>
       <p class="tk-links"><a href="user_guide/clustering.html">Guide</a><a href="api/clustering.html">API</a></p>
     </div>

     <div class="tk-task tk-c-ad" id="task-anomaly">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <path class="a" d="M2,30 L10,26 L16,31 L22,27 L28,30 L33,6 L38,30 L46,27 L52,31 L58,26 L66,30 L72,27 L78,29"/>
         <circle class="f" cx="33" cy="6" r="3.4"/>
       </svg>
       <h3>Anomaly detection</h3>
       <p class="tk-n">39 <small>algorithms</small></p>
       <p>Score every point of a series and flag the unusual ones; evaluated with AUC and VUS.</p>
       <p class="tk-chips"><span>25 statistical</span><span>10 neural</span><span>4 foundation</span></p>
       <p class="tk-links"><a href="user_guide/anomaly_detection.html">Guide</a><a href="api/anomaly_detection.html">API</a></p>
     </div>

     <div class="tk-task tk-c-fc" id="task-forecasting">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <rect class="w" x="46" y="2" width="32" height="36" rx="3"/>
         <path class="a" d="M2,28 C8,28 10,14 16,16 C22,18 24,30 30,28 C36,26 38,12 46,14"/>
         <path class="b dash" d="M46,14 C52,16 56,26 62,24 C68,22 72,10 78,10"/>
       </svg>
       <h3>Forecasting</h3>
       <p class="tk-n">93 <small>algorithms</small></p>
       <p>Predict future values with statistical, machine-learning, deep and zero-shot foundation models.</p>
       <p class="tk-chips"><span>37 statistical &amp; ML</span><span>44 neural</span><span>12 foundation</span></p>
       <p class="tk-links"><a href="user_guide/forecasting.html">Guide</a><a href="api/forecasting.html">API</a></p>
     </div>

     <div class="tk-task tk-c-dist" id="task-distance">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <path class="a" d="M2,12 C12,4 18,4 26,12 C34,20 42,8 52,8 C62,8 70,16 78,12"/>
         <path class="b" d="M2,32 C10,32 16,22 26,24 C36,26 40,34 50,30 C60,26 68,22 78,28"/>
         <path class="dash t" d="M14,6 L12,30 M26,12 L26,24 M42,10 L40,32 M62,10 L60,27"/>
       </svg>
       <h3>Distance measures</h3>
       <p class="tk-n">52 <small>measures</small></p>
       <p>Lock-step, elastic, kernel and embedding distances such as DTW, plus lower bounds for fast search.</p>
       <p class="tk-chips"><span>29 measures</span><span>23 lower bounds</span></p>
       <p class="tk-links"><a href="user_guide/distance.html">Guide</a><a href="api/distance.html">API</a></p>
     </div>

     <div class="tk-task tk-c-tr" id="task-transforms">
       <svg viewBox="0 0 80 40" aria-hidden="true">
         <path class="t" d="M2,30 C10,30 14,6 22,8 C30,10 32,30 40,26"/>
         <path class="t" d="M44,20 L52,20 M48,16 L52,20 L48,24"/>
         <path class="a" d="M56,24 C61,24 63,14 67,15 C72,16 73,24 78,22"/>
       </svg>
       <h3>Transforms &amp; utilities</h3>
       <p class="tk-n">24 <small>transforms</small></p>
       <p>Normalisation and transformation models, dataset loaders and metrics shared by every task.</p>
       <p class="tk-chips"><span>17 transforms</span><span>7 normalisers</span></p>
       <p class="tk-links"><a href="api/transforms.html">API</a><a href="api/utils.html">Utils</a></p>
     </div>

   </div>

One interface for every task
----------------------------

Models are plain Python classes with ``fit`` and ``predict`` (or ``decision_function`` for
anomaly scores), so they drop into existing scikit-learn workflows.

.. tab-set::
   :class: tk-code-tabs

   .. tab-item:: Classification

      .. code-block:: python

         import numpy as np
         from pytskit.classification import RocketClassifier

         # Two classes of noisy sine waves with different frequencies
         # X: (n_samples, n_channels, n_timepoints)
         rng = np.random.default_rng(0)
         t = np.linspace(0, 1, 100)
         y = np.arange(60) % 2
         X = np.sin(2 * np.pi * (3 + 5 * y[:, None]) * t)[:, None, :] + 0.2 * rng.standard_normal((60, 1, 100))
         X_train, X_test, y_train, y_test = X[:40], X[40:], y[:40], y[40:]

         model = RocketClassifier(n_kernels=500, random_state=0)
         model.fit(X_train, y_train)
         print("accuracy:", (model.predict(X_test) == y_test).mean())

   .. tab-item:: Clustering

      .. code-block:: python

         import numpy as np
         from pytskit.transform import create_normalizer
         from pytskit.clustering import KShapeCluster

         # Three groups of series: sine waves with 1, 3 and 8 cycles
         # X: (n_samples, n_channels, n_timepoints)
         rng = np.random.default_rng(0)
         t = np.linspace(0, 2 * np.pi, 100)
         y = np.arange(30) % 3
         X = np.sin(np.array([1, 3, 8])[y][:, None] * t)[:, None, :] + 0.1 * rng.standard_normal((30, 1, 100))

         normalizer, X = create_normalizer("zscore", X)  # k-Shape compares z-normalized shapes
         X = X[:, 0, :]  # for univariate data, KShapeCluster takes (n_samples, n_timepoints)

         np.random.seed(0)
         model = KShapeCluster(n_clusters=3)
         model.fit(X)
         print("clusters:", model.predict(X))

   .. tab-item:: Anomaly detection

      .. code-block:: python

         import numpy as np
         from pytskit.utils import find_length_rank
         from pytskit.anomaly_detection import IForest, get_metrics

         # A sine wave with a flat, noisy segment at 1200-1250
         # data: (n_timepoints, n_channels)
         rng = np.random.default_rng(0)
         data = np.sin(2 * np.pi * np.arange(2000) / 50) + 0.1 * rng.standard_normal(2000)
         data[1200:1250] = 0.1 * rng.standard_normal(50)
         data = data.reshape(-1, 1)
         label = np.zeros(2000, dtype=int)
         label[1200:1250] = 1

         window = find_length_rank(data, rank=1)
         model = IForest(slidingWindow=window, random_state=0)
         model.fit(data)
         score = model.decision_function(data)
         results = get_metrics(score, label, slidingWindow=window)
         print({name: round(float(results[name]), 3) for name in ["AUC-ROC", "VUS-ROC"]})

   .. tab-item:: Forecasting

      .. code-block:: python

         import numpy as np
         import pandas as pd
         from pytskit.forecasting import ArimaForecaster, evaluate_model

         # Hourly series with a daily pattern; the last 24 hours are kept for testing
         rng = np.random.default_rng(0)
         n = np.arange(500)
         df = pd.DataFrame({
             "id": "A",
             "date": pd.date_range("2024-01-01", periods=500, freq="h"),
             "y": 10 * np.sin(2 * np.pi * n / 24) + rng.standard_normal(500),
         })
         train_df, test_df = df.iloc[:-24], df.iloc[-24:]

         model = ArimaForecaster(pred_len=24,
                                 model_config={"model": "ARIMA", "order": [2, 0, 1]},
                                 dataset_config={"frequency": "h"})
         model.fit(data_df=train_df)
         pred_df = model.predict(context_df=train_df, return_type="dataframe")
         print(evaluate_model(true_val=test_df[["y"]].to_numpy(), prediction=pred_df[["y"]].to_numpy(),
                              selected_metrics=["mse", "mae"]))

   .. tab-item:: Distance

      .. code-block:: python

         import numpy as np
         from pytskit.distance import sbd_d_measure

         # 10 random walks: (n_samples, n_channels, n_timepoints)
         X = np.random.default_rng(0).standard_normal((10, 1, 100)).cumsum(axis=2)

         D = sbd_d_measure(X[:5], X[5:])  # 5 x 5 pairwise shape-based distance (SBD) matrix
         print(D.round(3))

Highlights
----------

.. raw:: html

   <div class="tk-highlights">
     <div><b>Breadth and depth</b><span>Six core analysis tasks, with statistical, neural-network and foundation-model methods.</span></div>
     <div><b>scikit-learn compatible</b><span>Familiar <code>fit</code> / <code>predict</code> estimators that work with existing pipelines and tooling.</span></div>
     <div><b>Built for benchmarking</b><span>Model configs and evaluation metrics for fair comparisons on public and custom datasets.</span></div>
     <div><b>Runs from one install</b><span>Statistical, deep and foundation models share one environment, built on scikit-learn and PyTorch.</span></div>
   </div>

Citation
--------

If pytskit helps your research, please cite it:

.. code-block:: bibtex

   @misc{pytskit2026,
     title  = {pytskit: A Comprehensive Time Series Toolkit},
     author = {{pytskit contributors at the DATUM Lab}},
     year   = {2026}
   }

Affiliations
------------

pytskit is developed by researchers at:

.. raw:: html

   <div class="tk-affiliations">
     <a href="https://www.osu.edu/" title="The Ohio State University"><img src="_static/logos/osu.svg" alt="The Ohio State University" class="tk-osu dark-light"></a>
     <a href="https://www.auth.gr/en/" title="Aristotle University of Thessaloniki"><img src="_static/logos/auth.webp" alt="Aristotle University of Thessaloniki" class="tk-auth dark-light"></a>
   </div>

.. toctree::
   :hidden:

   Installation <installation>
   User Guide <user_guide/index>
   API Reference <api/index>
   Models <availability>
   Contributing <contributing>
