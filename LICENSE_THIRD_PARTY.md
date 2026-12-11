# Third-party licences

pytskit is released under the Apache License 2.0 (see `LICENSE`). Parts of it are adapted from the projects
below, which keep their own copyright and licence. These files were changed for pytskit: imports, interfaces and,
in places, the code itself. File paths are relative to `pytskit/`.

## Overview

| Project | Licence | Used in |
|---|---|---|
| [ACAT-SCUT/CycleNet](https://github.com/ACAT-SCUT/CycleNet) | Apache-2.0 | `forecasting/TSB_FCST/models/CycleNet.py`, `forecasting/TSB_FCST/models/CycleiTransformer.py`, `forecasting/TSB_FCST/models/LDLinear.py`, `forecasting/TSB_FCST/models/RMLP.py` |
| [aeon-toolkit/aeon](https://github.com/aeon-toolkit/aeon) | BSD-3-Clause | `classification/dictionary/BossSPClassifier.py`, `classification/dictionary/ContractableBOSSClassifier.py`, `classification/dictionary/TDEClassifier.py`, `classification/dictionary/WEASELClassifier.py`, `classification/dictionary/WEASEL_MUSEClassifier.py`, `classification/dictionary/__init__.py`, `classification/dictionary/boss.py`, `classification/dictionary/bossvs.py`, `classification/dictionary/saxvsm.py`, `classification/dictionary/sfa/`, `classification/intervals/CanonicalIntervalForest.py`, `classification/intervals/ContinuousIntervalTree.py`, `classification/intervals/DrCIFClassifier.py`, `classification/intervals/RandomIntervalSpectralEnsemble.py`, `classification/intervals/__init__.py`, `classification/randomized_kernels/__init__.py`, `classification/randomized_kernels/randomized_kernel_classifier.py`, `classification/randomized_kernels/arsenal/arsenal.py`, `classification/randomized_kernels/hydra_multirocket/hydra_multirocket.py`, `classification/randomized_kernels/minirocket/__init__.py`, `classification/randomized_kernels/minirocket/minirocket.py`, `classification/randomized_kernels/multirocket/multirocket.py`, `classification/randomized_kernels/rocket/rocket.py`, `classification/randomized_kernels/rocket/rocket_numba.py`, `classification/shapelet/RDST.py`, `distance/distance_measures/elastic/dtw_numba.py`, `distance/distance_measures/elastic/erp_numba.py`, `distance/distance_measures/elastic/lcss_numba.py`, `distance/distance_measures/elastic/lower_bounding_numba.py`, `distance/distance_measures/elastic/twe_numba.py`, `utils/data/data_preprocessing.py`, `utils/helpers/tsc_data_lists.py` |
| [ahstat/affiliation-metrics-py](https://github.com/ahstat/affiliation-metrics-py) | MIT | `anomaly_detection/evaluation/affiliation/` |
| [aladdinpersson/Machine-Learning-Collection](https://github.com/aladdinpersson/Machine-Learning-Collection) | MIT | `forecasting/TSB_FCST/models/BiLstm.py`, `forecasting/TSB_FCST/models/Cnn.py`, `forecasting/TSB_FCST/models/Gru.py`, `forecasting/TSB_FCST/models/Lstm.py`, `forecasting/TSB_FCST/models/Rnn.py` |
| [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) | Apache-2.0 | `anomaly_detection/models/Chronos.py`, `anomaly_detection/models/chronos/`, `anomaly_detection/models/chronos/chronos2/`, `clustering/CHRONOS/ChronosCluster.py`, `clustering/CHRONOS/chronos/`, `clustering/CHRONOS/chronos/chronos2/`, `forecasting/TSB_FCST/models/chronos/`, `forecasting/TSB_FCST/models/chronos/chronos2/` |
| [autogluon/autogluon](https://github.com/autogluon/autogluon) | Apache-2.0 | `anomaly_detection/models/chronos/`, `anomaly_detection/models/chronos/chronos2/`, `clustering/CHRONOS/chronos/`, `clustering/CHRONOS/chronos/chronos2/`, `forecasting/TSB_FCST/models/chronos/`, `forecasting/TSB_FCST/models/chronos/chronos2/` |
| [awslabs/gluonts](https://github.com/awslabs/gluonts) | Apache-2.0 | `forecasting/TSB_FCST/data/timefeatures.py`, `forecasting/TSB_FCST/layers/` |
| [baraline/convst](https://github.com/baraline/convst) | BSD-2-Clause | `classification/shapelet/RDST.py` |
| [bdy9527/SDCN](https://github.com/bdy9527/SDCN) | Apache-2.0 | `clustering/DeepLearning/models/SDCN/` |
| [bentrevett/pytorch-seq2seq](https://github.com/bentrevett/pytorch-seq2seq) | MIT | `forecasting/TSB_FCST/models/Seq2seq.py` |
| [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) | Apache-2.0 | `forecasting/TSB_FCST/models/DLinear.py`, `forecasting/TSB_FCST/models/LDLinear.py`, `forecasting/TSB_FCST/models/NLinear.py` |
| [cure-lab/SCINet](https://github.com/cure-lab/SCINet) | Apache-2.0 | `forecasting/TSB_FCST/models/SCINet.py` |
| [DataDog/toto](https://github.com/DataDog/toto) | Apache-2.0 | `forecasting/TSB_FCST/models/toto_utils/data/util/__init__.py`, `forecasting/TSB_FCST/models/toto_utils/data/util/dataset.py`, `forecasting/TSB_FCST/models/toto_utils/inference/`, `forecasting/TSB_FCST/models/toto_utils/model/` |
| [decisionintelligence/DUET](https://github.com/decisionintelligence/DUET) | MIT | `forecasting/TSB_FCST/layers/RevIN.py`, `forecasting/TSB_FCST/layers/duet_layer.py`, `forecasting/TSB_FCST/layers/masked_attention.py`, `forecasting/TSB_FCST/models/FITS.py`, `forecasting/TSB_FCST/models/duet.py` |
| [decisionintelligence/TFB](https://github.com/decisionintelligence/TFB) | MIT | `forecasting/TSB_FCST/models/FITS.py`, `forecasting/TSB_FCST/models/duet.py` |
| [flaviovdf/pyksc](https://github.com/flaviovdf/pyksc) | BSD-3-Clause | `clustering/PyKSC/KSCCluster.py`, `clustering/PyKSC/__init__.py` |
| [FlorentF9/DeepTemporalClustering](https://github.com/FlorentF9/DeepTemporalClustering) | MIT | `clustering/DeepLearning/models/DTC/DTCCluster.py` |
| [google-research/timesfm](https://github.com/google-research/timesfm) | Apache-2.0 | `anomaly_detection/models/TimesFM.py`, `anomaly_detection/models/timesfm/`, `forecasting/TSB_FCST/models/timesfm/`, `forecasting/TSB_FCST/models/timesfm/torch/` |
| [huggingface/transformers](https://github.com/huggingface/transformers) | Apache-2.0 | `anomaly_detection/models/chronos/chronos2/layers.py`, `anomaly_detection/models/chronos/chronos2/model.py`, `clustering/CHRONOS/chronos/chronos2/layers.py`, `clustering/CHRONOS/chronos/chronos2/model.py`, `forecasting/TSB_FCST/models/chronos/chronos2/layers.py`, `forecasting/TSB_FCST/models/chronos/chronos2/model.py` |
| [imperial-qore/TranAD](https://github.com/imperial-qore/TranAD) | BSD-3-Clause | `anomaly_detection/models/TranAD.py` |
| [intive-DataScience/tbats](https://github.com/intive-DataScience/tbats) | MIT | `forecasting/TSB_FCST/models/BATS.py`, `forecasting/TSB_FCST/models/TBATS.py` |
| [johannfaouzi/pyts](https://github.com/johannfaouzi/pyts) | BSD-3-Clause | `classification/approximation/`, `classification/dictionary/bossvs.py`, `classification/dictionary/saxvsm.py`, `classification/shapelet/CrossEntropyLearningShapelets.py`, `classification/shapelet/LearningShapelets.py`, `classification/shapelet/UnivariateClassifierMixin.py`, `classification/tsbf/TSBFClassifier.py`, `classification/tsbf/__init__.py`, `transform/shapelet_transform.py`, `transform/feature_extraction/bag_of_words.py`, `transform/imaging/` |
| [johnma2006/mamba-minimal](https://github.com/johnma2006/mamba-minimal) | Apache-2.0 | `forecasting/TSB_FCST/models/MambaSimple.py` |
| [KimMeen/Time-LLM](https://github.com/KimMeen/Time-LLM) | Apache-2.0 | `forecasting/TSB_FCST/models/TimeLLM.py` |
| [liuxu77/UniTime](https://github.com/liuxu77/UniTime) | Apache-2.0 | `forecasting/TSB_FCST/models/unitime.py`, `forecasting/TSB_FCST/models/unitimegpt2.py` |
| [locuslab/TCN](https://github.com/locuslab/TCN) | MIT | `distance/libraries/tloss/networks/causal_cnn.py`, `forecasting/TSB_FCST/models/Tcn.py` |
| [lss-1138/SparseTSF](https://github.com/lss-1138/SparseTSF) | Apache-2.0 | `forecasting/TSB_FCST/models/SparseTSF.py` |
| [manigalati/usad](https://github.com/manigalati/usad) | BSD-3-Clause | `anomaly_detection/models/USAD.py` |
| [matsui528/nanopq](https://github.com/matsui528/nanopq) | MIT | `distance/distance_measures/embedding/GRAIL/OPQ.py`, `distance/distance_measures/embedding/GRAIL/PQ.py` |
| [mims-harvard/UniTS](https://github.com/mims-harvard/UniTS) | MIT | `forecasting/TSB_FCST/models/UniTS.py` |
| [moment-timeseries-foundation-model/moment](https://github.com/moment-timeseries-foundation-model/moment) | MIT | `anomaly_detection/models/MOMENT.py`, `anomaly_detection/models/momentfm/`, `clustering/MOMENT/MomentCluster.py`, `clustering/MOMENT/momentfm/`, `forecasting/TSB_FCST/models/momentfm/` |
| [Mottl/hurst](https://github.com/Mottl/hurst) | MIT | `anomaly_detection/utils/hurst.py` |
| [NetManAIOps/donut](https://github.com/NetManAIOps/donut) | MIT | `anomaly_detection/models/Donut.py` |
| [NetManAIOps/OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly) | MIT | `anomaly_detection/models/OmniAnomaly.py` |
| [Nixtla/statsforecast](https://github.com/Nixtla/statsforecast) | Apache-2.0 | `forecasting/TSB_FCST/models/ARCH.py`, `forecasting/TSB_FCST/models/Adida.py`, `forecasting/TSB_FCST/models/AutoCES.py`, `forecasting/TSB_FCST/models/Croston.py`, `forecasting/TSB_FCST/models/GARCH.py`, `forecasting/TSB_FCST/models/IMAPA.py`, `forecasting/TSB_FCST/models/util/statsforecast_utils.py` |
| [philipperemy/n-beats](https://github.com/philipperemy/n-beats) | MIT | `forecasting/TSB_FCST/models/Nbeats.py` |
| [sahandha/eif](https://github.com/sahandha/eif) | UIUC/NCSA | `anomaly_detection/models/EIF.py` |
| [sktime/sktime](https://github.com/sktime/sktime) | BSD-3-Clause | `classification/dictionary/BossSPClassifier.py`, `classification/dictionary/ContractableBOSSClassifier.py`, `classification/dictionary/TDEClassifier.py`, `classification/dictionary/WEASELClassifier.py`, `classification/dictionary/WEASEL_MUSEClassifier.py`, `classification/dictionary/__init__.py`, `classification/dictionary/boss.py`, `classification/dictionary/bossvs.py`, `classification/dictionary/saxvsm.py`, `classification/dictionary/sfa/`, `classification/distance/`, `classification/feature_extraction/`, `classification/intervals/CanonicalIntervalForest.py`, `classification/intervals/ContinuousIntervalTree.py`, `classification/intervals/DrCIFClassifier.py`, `classification/intervals/RandomIntervalSpectralEnsemble.py`, `classification/intervals/__init__.py`, `classification/kernel/__init__.py`, `classification/kernel/svc.py`, `classification/randomized_kernels/__init__.py`, `classification/randomized_kernels/randomized_kernel_classifier.py`, `classification/randomized_kernels/arsenal/arsenal.py`, `classification/randomized_kernels/hydra_multirocket/hydra_multirocket.py`, `classification/randomized_kernels/minirocket/__init__.py`, `classification/randomized_kernels/minirocket/minirocket.py`, `classification/randomized_kernels/multirocket/multirocket.py`, `classification/randomized_kernels/rocket/rocket.py`, `classification/randomized_kernels/rocket/rocket_numba.py`, `classification/shapelet/`, `classification/shapelet/util/rotationForest.py`, `classification/tree/TSForestClassifier.py`, `classification/tree/__init__.py`, `classification/tree/BaseTSF/BaseTimeSeriesForest.py`, `classification/tree/BaseTSF/Slope.py`, `distance/distance_measures/elastic/dtw_numba.py`, `distance/distance_measures/elastic/erp_numba.py`, `distance/distance_measures/elastic/lcss.py`, `distance/distance_measures/elastic/lcss_numba.py`, `distance/distance_measures/elastic/lower_bounding.py`, `distance/distance_measures/elastic/lower_bounding_numba.py`, `distance/distance_measures/elastic/twe_numba.py`, `transform/segment.py`, `transform/shape_descriptors.py`, `transform/spectral.py`, `transform/feature_extraction/__init__.py`, `transform/feature_extraction/bag_of_words.py`, `transform/feature_extraction/catch22_transform.py`, `transform/feature_extraction/matrixprofile_transform.py`, `utils/x_y_validation.py`, `utils/helpers/tsc_data_lists.py`, `utils/metrics/` |
| [TheDatumOrg/kshape-python](https://github.com/TheDatumOrg/kshape-python) | MIT | `anomaly_detection/utils/kshape_model.py`, `anomaly_detection/utils/kshape_utils.py`, `clustering/kshape/KShapeCluster.py` |
| [TheDatumOrg/TSB-AD](https://github.com/TheDatumOrg/TSB-AD) | Apache-2.0 | `anomaly_detection/__init__.py`, `anomaly_detection/evaluation/`, `anomaly_detection/evaluation/affiliation/`, `anomaly_detection/models/AE.py`, `anomaly_detection/models/AnomalyTransformer.py`, `anomaly_detection/models/CBLOF.py`, `anomaly_detection/models/CNN.py`, `anomaly_detection/models/COF.py`, `anomaly_detection/models/COPOD.py`, `anomaly_detection/models/Chronos.py`, `anomaly_detection/models/Donut.py`, `anomaly_detection/models/EIF.py`, `anomaly_detection/models/FITS.py`, `anomaly_detection/models/HBOS.py`, `anomaly_detection/models/IForest.py`, `anomaly_detection/models/KMeansAD.py`, `anomaly_detection/models/KNN.py`, `anomaly_detection/models/LOF.py`, `anomaly_detection/models/LSTMAD.py`, `anomaly_detection/models/MCD.py`, `anomaly_detection/models/MOMENT.py`, `anomaly_detection/models/MatrixProfile.py`, `anomaly_detection/models/OCSVM.py`, `anomaly_detection/models/OmniAnomaly.py`, `anomaly_detection/models/PCA.py`, `anomaly_detection/models/POLY.py`, `anomaly_detection/models/RobustPCA.py`, `anomaly_detection/models/SAND.py`, `anomaly_detection/models/SR.py`, `anomaly_detection/models/TimesFM.py`, `anomaly_detection/models/TimesNet.py`, `anomaly_detection/models/TranAD.py`, `anomaly_detection/models/USAD.py`, `anomaly_detection/models/__init__.py`, `anomaly_detection/models/base.py`, `anomaly_detection/models/distance.py`, `anomaly_detection/models/feature.py`, `anomaly_detection/models/chronos/`, `anomaly_detection/models/chronos/chronos2/`, `anomaly_detection/models/momentfm/`, `anomaly_detection/models/timesfm/`, `anomaly_detection/utils/`, `utils/slidingWindows.py` |
| [thuml/Anomaly-Transformer](https://github.com/thuml/Anomaly-Transformer) | MIT | `anomaly_detection/models/AnomalyTransformer.py` |
| [thuml/Flowformer](https://github.com/thuml/Flowformer) | MIT | `classification/deep_learning/torch_models/FlowFormer.py`, `utils/data/data_loader.py` |
| [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) | MIT | `anomaly_detection/models/TimesNet.py`, `anomaly_detection/utils/torch_utility.py`, `forecasting/TSB_FCST/data/dataset.py`, `forecasting/TSB_FCST/data/timefeatures.py`, `forecasting/TSB_FCST/layers/`, `forecasting/TSB_FCST/models/Autoformer.py`, `forecasting/TSB_FCST/models/Crossformer.py`, `forecasting/TSB_FCST/models/DLinear.py`, `forecasting/TSB_FCST/models/ETSformer.py`, `forecasting/TSB_FCST/models/FEDformer.py`, `forecasting/TSB_FCST/models/FiLM.py`, `forecasting/TSB_FCST/models/FreTS.py`, `forecasting/TSB_FCST/models/Informer.py`, `forecasting/TSB_FCST/models/LightTS.py`, `forecasting/TSB_FCST/models/MICN.py`, `forecasting/TSB_FCST/models/MambaSimple.py`, `forecasting/TSB_FCST/models/Nonstationary_Transformer.py`, `forecasting/TSB_FCST/models/PatchTST.py`, `forecasting/TSB_FCST/models/Pyraformer.py`, `forecasting/TSB_FCST/models/Reformer.py`, `forecasting/TSB_FCST/models/SCINet.py`, `forecasting/TSB_FCST/models/SegRNN.py`, `forecasting/TSB_FCST/models/TFT.py`, `forecasting/TSB_FCST/models/TSMixer.py`, `forecasting/TSB_FCST/models/TiDE.py`, `forecasting/TSB_FCST/models/TimeMixer.py`, `forecasting/TSB_FCST/models/TimeXer.py`, `forecasting/TSB_FCST/models/TimesNet.py`, `forecasting/TSB_FCST/models/Transformer.py`, `forecasting/TSB_FCST/models/iTransformer.py` |
| [TimeEval/TimeEval-algorithms](https://github.com/TimeEval/TimeEval-algorithms) | MIT | `anomaly_detection/models/KMeansAD.py`, `anomaly_detection/models/RobustPCA.py` |
| [timeseriesAI/tsai](https://github.com/timeseriesAI/tsai) | Apache-2.0 | `classification/deep_learning/torch_models/gmlp.py`, `classification/deep_learning/torch_models/gru_fcn.py`, `classification/deep_learning/torch_models/layers.py`, `classification/deep_learning/torch_models/lstm_fcn.py`, `classification/deep_learning/torch_models/mlp.py`, `classification/deep_learning/torch_models/tcn.py`, `classification/deep_learning/torch_models/xcm.py` |
| [tslearn-team/tslearn](https://github.com/tslearn-team/tslearn) | BSD-2-Clause | `anomaly_detection/utils/kshape_model.py`, `anomaly_detection/utils/kshape_utils.py` |
| [unit8co/darts](https://github.com/unit8co/darts) | Apache-2.0 | `forecasting/TSB_FCST/models/NaiveModels.py` |
| [VEWOXIC/FITS](https://github.com/VEWOXIC/FITS) | Apache-2.0 | `anomaly_detection/models/FITS.py`, `forecasting/TSB_FCST/models/FITS.py` |
| [White-Link/UnsupervisedScalableRepresentationLearningTimeSeries](https://github.com/White-Link/UnsupervisedScalableRepresentationLearningTimeSeries) | Apache-2.0 | `distance/libraries/tloss/`, `distance/libraries/tloss/losses/__init__.py`, `distance/libraries/tloss/losses/triplet_loss.py`, `distance/libraries/tloss/networks/` |
| [yuezhihan/ts2vec](https://github.com/yuezhihan/ts2vec) | MIT | `distance/libraries/ts2vec/`, `distance/libraries/ts2vec/models/` |
| [yzhao062/pyod](https://github.com/yzhao062/pyod) | BSD-2-Clause | `anomaly_detection/models/AE.py`, `anomaly_detection/models/AnomalyTransformer.py`, `anomaly_detection/models/CBLOF.py`, `anomaly_detection/models/CNN.py`, `anomaly_detection/models/COF.py`, `anomaly_detection/models/COPOD.py`, `anomaly_detection/models/Chronos.py`, `anomaly_detection/models/Donut.py`, `anomaly_detection/models/EIF.py`, `anomaly_detection/models/FITS.py`, `anomaly_detection/models/HBOS.py`, `anomaly_detection/models/IForest.py`, `anomaly_detection/models/KMeansAD.py`, `anomaly_detection/models/KNN.py`, `anomaly_detection/models/LOF.py`, `anomaly_detection/models/LSTMAD.py`, `anomaly_detection/models/MCD.py`, `anomaly_detection/models/MOMENT.py`, `anomaly_detection/models/MatrixProfile.py`, `anomaly_detection/models/OCSVM.py`, `anomaly_detection/models/OmniAnomaly.py`, `anomaly_detection/models/PCA.py`, `anomaly_detection/models/POLY.py`, `anomaly_detection/models/RobustPCA.py`, `anomaly_detection/models/SAND.py`, `anomaly_detection/models/SR.py`, `anomaly_detection/models/TimesFM.py`, `anomaly_detection/models/TimesNet.py`, `anomaly_detection/models/TranAD.py`, `anomaly_detection/models/USAD.py`, `anomaly_detection/models/__init__.py`, `anomaly_detection/models/base.py`, `anomaly_detection/models/distance.py`, `anomaly_detection/models/feature.py`, `anomaly_detection/models/chronos/`, `anomaly_detection/models/chronos/chronos2/`, `anomaly_detection/models/momentfm/`, `anomaly_detection/models/timesfm/` |

## Notices from Apache-2.0 projects

The full Apache License 2.0 text is in `LICENSE`.

### amazon-science/chronos-forecasting

```
Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
```

### autogluon/autogluon

```
AutoML for Text, Image, and Tabular Data
Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
```

### awslabs/gluonts

```
Gluon Time Series
Copyright 2018-2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
```

### cure-lab/LTSF-Linear

```
Copyright 2022 DLinear Authors.
```

### DataDog/toto

```
Datadog Toto
Copyright [2005-Present] Datadog, Inc.
This product includes software developed at Datadog (https://www.datadoghq.com/).
```

### johnma2006/mamba-minimal

```
Copyright 2023 Tri Dao, Albert Gu
```

### Nixtla/statsforecast

```
Copyright 2022 Nixtla
```

### unit8co/darts

```
Copyright 2019 Unit8 SA
```

### White-Link/UnsupervisedScalableRepresentationLearningTimeSeries

```
Copyright 2019 Jean-Yves Franceschi, Aymeric Dieuleveut, Martin Jaggi

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## Full texts of the other licences

### aeon-toolkit/aeon (BSD-3-Clause)

```
BSD 3-Clause License

Copyright (c) The aeon developers.
Copyright (c) 2022 The sktime developers.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### ahstat/affiliation-metrics-py (MIT)

```
MIT License

Copyright (c) 2022 Alexis Huet and others

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### aladdinpersson/Machine-Learning-Collection (MIT)

```
MIT License

Copyright (c) 2020 Aladdin Persson

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### baraline/convst (BSD-2-Clause)

```
BSD 2-Clause License

Copyright (c) 2021, Antoine Guillaume
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### bentrevett/pytorch-seq2seq (MIT)

```
MIT License

Copyright (c) 2018 Ben Trevett

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### decisionintelligence/DUET (MIT)

```
MIT License

Copyright (c) 2024 Huawei Technologies Co., Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### decisionintelligence/TFB (MIT)

```
MIT License

Copyright (c) 2024 Huawei Technologies Co., Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### flaviovdf/pyksc (BSD-3-Clause)

```
Copyright (c) 2012-2014, pyksc developers
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the pyksc nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### FlorentF9/DeepTemporalClustering (MIT)

```
MIT License

Copyright (c) 2019 Florent Forest

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### imperial-qore/TranAD (BSD-3-Clause)

```
BSD 3-Clause License

Copyright (c) 2022, Shreshth Tuli
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### intive-DataScience/tbats (MIT)

```
MIT License

Copyright (C) 2019 intive (intive.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### johannfaouzi/pyts (BSD-3-Clause)

```
Copyright (c) 2018, Johann Faouzi and pyts contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of pyts nor the names of its contributors may be used to
  endorse or promote products derived from this software without specific
  prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### locuslab/TCN (MIT)

```
MIT License

Copyright (c) 2018 CMU Locus Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### manigalati/usad (BSD-3-Clause)

```
BSD License

Copyright (c) 2020, EURECOM
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice, this
  list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from this
  software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.
```

### matsui528/nanopq (MIT)

```
MIT License

Copyright (c) 2018 Yusuke Matsui

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### mims-harvard/UniTS (MIT)

```
MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### moment-timeseries-foundation-model/moment (MIT)

```
MIT License

Copyright (c) 2024 Auton Lab, Carnegie Mellon University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Mottl/hurst (MIT)

```
MIT License

Copyright (c) 2017 Dmitry A. Mottl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### NetManAIOps/donut (MIT)

The project declares the MIT licence in its `setup.py` (author: Haowen Xu) and has no separate licence file.

### NetManAIOps/OmniAnomaly (MIT)

```
MIT License

Copyright (c) 2021 NetManAIOps-OmniAnomaly

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### philipperemy/n-beats (MIT)

```
MIT License

Copyright (c) 2019 Philippe Rémy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### sahandha/eif (UIUC/NCSA)

```
Copyright (c) 2018 University of Illinois at Urbana-Champaign
All rights reserved.

Developed by: 	  Matias Carrasco Kind & Sahand Hariri
                  NCSA/UIUC

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.
Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.
Neither the names of Matias Carrasco Kind, Sahand Hariri, University of Illinois at Urbana-Champaign and NCSA, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
```

### sktime/sktime (BSD-3-Clause)

```
BSD 3-Clause License

Copyright (c) 2019 - present, The sktime developers.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### TheDatumOrg/kshape-python (MIT)

```
MIT License

Copyright (c) 2022 The Datum Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### thuml/Anomaly-Transformer (MIT)

```
MIT License

Copyright (c) 2022 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### thuml/Flowformer (MIT)

```
MIT License

Copyright (c) 2022 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### thuml/Time-Series-Library (MIT)

```
MIT License

Copyright (c) 2021 THUML @ Tsinghua University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### TimeEval/TimeEval-algorithms (MIT)

```
MIT License

Copyright (c) 2020-2023 Phillip Wenig and Sebastian Schmidl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


MIT License

Copyright (c) 2020-2022 Phillip Wenig and Sebastian Schmidl

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### tslearn-team/tslearn (BSD-2-Clause)

```
BSD 2-Clause License

Copyright (c) 2017, Romain Tavenard
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### yuezhihan/ts2vec (MIT)

```
MIT License

Copyright (c) 2022 Zhihan Yue

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### yzhao062/pyod (BSD-2-Clause)

```
BSD 2-Clause License

Copyright (c) 2018, Yue Zhao
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
