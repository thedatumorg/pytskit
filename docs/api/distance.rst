Distance Measures
=================

A distance measure quantifies the dissimilarity between two time series, an operation essential for downstream tasks such as classification, anomaly detection, and clustering. pytskit's distance module provides a comprehensive library of **29** standalone measures. To address the high computational complexity of elastic measures, the module integrates GLB framework, which provides **23** efficient lower bounds for the 7 elastic measures. This feature enables substantial computational speed-ups, making these measures practical for large-scale datasets.

.. contents::
   :local:
   :depth: 1
   :backlinks: none
   :class: tk-jump


Standalone Distance Measures
----------------------------

.. note::
   **Naming Convention:**
   Many measures come in **Dependent** (``_d_``) and **Independent** (``_i_``) variants.

   * **Dependent**: Handles the channel dependencies, computing the distance jointly across all dimensions.
   * **Independent**: Computes distance for each dimension separately, then sums them.


This category includes all **29 standalone measures**, ranging from simple geometric metrics to complex elastic and kernel-based distances.

Lock-Step Measures
~~~~~~~~~~~~~~~~~~~~~
**11** standard metrics comparing time steps one-to-one.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.l2_measure
   ~pytskit.distance.l1_measure
   ~pytskit.distance.avg_l1_inf_measure
   ~pytskit.distance.lorentzian_measure
   ~pytskit.distance.canberra_measure
   ~pytskit.distance.clark_measure
   ~pytskit.distance.chord_measure
   ~pytskit.distance.emanon4_measure
   ~pytskit.distance.jaccard_measure
   ~pytskit.distance.soergel_measure
   ~pytskit.distance.topsoe_measure


Elastic Measures
~~~~~~~~~~~~~~~~
**5** elastic distance measures that handle temporal misalignment via warping (DTW, LCSS, ERP, TWE, MSM).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.dtw_d_measure
   ~pytskit.distance.dtw_i_measure
   ~pytskit.distance.lcss_d_measure
   ~pytskit.distance.lcss_i_measure
   ~pytskit.distance.erp_d_measure
   ~pytskit.distance.erp_i_measure
   ~pytskit.distance.twe_d_measure
   ~pytskit.distance.twe_i_measure
   ~pytskit.distance.msm_d_measure
   ~pytskit.distance.msm_i_measure


Kernel-based Measures
~~~~~~~~~~~~~~~~~~~~~
**4** distance measures using kernels.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.gak_d_measure
   ~pytskit.distance.gak_i_measure
   ~pytskit.distance.kdtw_d_measure
   ~pytskit.distance.kdtw_i_measure
   ~pytskit.distance.rbf_measure
   ~pytskit.distance.sink_d_measure
   ~pytskit.distance.sink_d_denom_measure
   ~pytskit.distance.sink_i_measure
   ~pytskit.distance.sink_i_denom_measure


Embeddding-based Measures
~~~~~~~~~~~~~~~~~~~~~~~~~

**5** distance measures using time series embeddings.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.grail_d_measure
   ~pytskit.distance.grail_d_denom_measure
   ~pytskit.distance.grail_i_measure
   ~pytskit.distance.grail_i_denom_measure
   ~pytskit.distance.pca_measure
   ~pytskit.distance.tloss_d_measure
   ~pytskit.distance.tloss_i_measure
   ~pytskit.distance.eros_measure
   ~pytskit.distance.ts2vec_d_measure
   ~pytskit.distance.ts2vec_i_measure


Other Measures
~~~~~~~~~~~~~~~~~~~~~
**4** additional distance measures.


.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.kl_d_measure
   ~pytskit.distance.kl_i_measure
   ~pytskit.distance.hmm_rescale_d_measure
   ~pytskit.distance.hmm_rescale_i_measure
   ~pytskit.distance.catch22_i_measure
   ~pytskit.distance.sbd_d_measure
   ~pytskit.distance.sbd_i_measure


Distance Lower Bounds
---------------------

This category includes **23 lower bounding functions**. These are strictly faster than their exact counterparts and are used to prune search spaces in clustering and retrieval tasks.

DTW Bounds
~~~~~~~~~~

**5** efficient lower bounds for DTW (Dynamic Time Warping).

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.lb_keogh_measure
   ~pytskit.distance.glb_dtw_measure
   ~pytskit.distance.lb_kim_measure
   ~pytskit.distance.lb_new_measure
   ~pytskit.distance.lb_improved_measure


Other Metric Bounds
~~~~~~~~~~~~~~~~~~~
**12** efficient lower bounds for ERP, LCSS, MSM, TWED, EDR, and SWALE.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.lb_erp_measure
   ~pytskit.distance.lb_kim_erp_measure
   ~pytskit.distance.lb_keogh_erp_measure
   ~pytskit.distance.glb_erp_measure
   ~pytskit.distance.lb_keogh_lcss_measure
   ~pytskit.distance.glb_lcss_measure
   ~pytskit.distance.glb_edr_measure
   ~pytskit.distance.glb_swale_measure
   ~pytskit.distance.lb_msm_measure
   ~pytskit.distance.glb_msm_measure
   ~pytskit.distance.lb_twed_measure
   ~pytskit.distance.glb_twed_measure


Advanced & Breakdown Bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~
**6** advanced methods including cascading bounds and component breakdowns.

.. autosummary::
   :toctree: generated/
   :nosignatures:

   ~pytskit.distance.cas_keogh_new_measure
   ~pytskit.distance.cas_keogh_improved_measure
   ~pytskit.distance.cas_keogh_glb_measure
   ~pytskit.distance.breakdown_queryonly_measure
   ~pytskit.distance.breakdown_queryboundary_measure
   ~pytskit.distance.breakdown_querydata_measure
