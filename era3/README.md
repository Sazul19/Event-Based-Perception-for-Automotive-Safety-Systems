# Era 3: ASyNet Sparse VGG13 on N-Cars (Reproduction)

**Model:** Asynchronous sparse convolutional network, sparse VGG13 (Messikommer et al., ECCV 2020)
**Task:** Event-based binary classification (car vs. background) on N-Cars, stratified 30% subset
**Contributor:** Dharani

## 1. Summary

The official ASyNet implementation was run in Google Colab on a stratified 30% subset of N-Cars.
The run trains the sparse VGG13 and a dense VGG13 baseline on event histograms, checks that
asynchronous and synchronous sparse layers give the same outputs, and measures how much computation
asynchronous updates save.

| | Published | Reproduced |
|---|---|---|
| Sparse VGG13 test accuracy | 94.4% (full N-Cars) | **86.06%** (30% subset, 2,582 test samples) |

The two figures are not directly comparable: the reproduction trains on about 30% of the data, for a
limited number of epochs.

ASyNet was published after EST (Era 4), but it is placed in Era 3 because the reproduced model
classifies event histograms with a CNN, the event-to-frame approach of that era. Its sparse,
asynchronous execution anticipates the efficiency focus of Era 5.

## 2. Environment

| Item | Value |
|---|---|
| Platform | Google Colab, NVIDIA Tesla T4 |
| Python / PyTorch | 3.7 (Micromamba environment) / 1.10.2+cu113 |
| Sparse convolution | `SparseConvNet`, built with GCC 10 and CUDA 11.8 |
| Official repository | https://github.com/uzh-rpg/rpg_asynet, commit `b0262db06387ba93fb9abe6f0dd878dd3e76975f` |
| Storage | Code, environment cache, configs, checkpoints and logs on Google Drive (`MyDrive/rpg_asynet_workspace`); the dataset is read from local `/content` SSD |

## 3. Dataset

N-Cars, stratified 30% subset: 7,209 samples (4,165 training, 462 validation, 2,582 test),
100 x 120 resolution, two classes (`car`, `no_car`), 25,000-event windows, event histogram
representation (2 channels).

## 4. Changes to the original code

The patch is in [patches/rpg_asynet_colab_compat.patch](patches/rpg_asynet_colab_compat.patch)
(3 files, 11 insertions, 6 deletions):

- `training/trainer.py`: honours an `ASYNET_MAX_EPOCHS` environment variable so training stops
  cleanly within a Colab session.
- `layers/max_pool.py`, `models/dense_VGG.py`: `.view` replaced with `.reshape` for compatibility.

Test-set metrics were computed with a separate evaluation step in the notebook.

## 5. Results

### Classification (test set, 2,582 samples)

| Model | Checkpoint | Accuracy | Precision (car) | Recall (car) | F1 (car) | ROC AUC | ms / sample |
|---|---|---|---|---|---|---|---|
| Sparse VGG13 (`fb_sparse_vgg`) | `model_step_5.pth` | **86.06%** | 82.91% | 91.58% | 87.03% | 0.948 | 12.19 |
| Dense VGG13 (`dense_vgg`) | `model_step_0.pth` | 48.92% | 0.00% | 0.00% | 0.00% | 0.605 | 11.58 |

The dense baseline result is **not a valid comparison**: it was evaluated from the step-0
checkpoint and predicts `no_car` for every sample (confusion matrix: 1,263 TN, 1,319 FN, no
positives).

### Asynchronous vs. synchronous equivalence

The layer-level unit tests (`sparse_conv2D_test.py`, `sparse_conv2D_cpp_test.py`,
`sparse_max_pooling_test.py`) passed: 12 tests, OK. `sparse_VGG_test.py` was skipped because it
hard-codes settings that do not apply to this setup.

### Computation per update (sliding-window evaluation)

Mean number of active sites processed per update (lower means less computation):

| Mode | 1 new event | 100 new events |
|---|---|---|
| Asynchronous sparse | 21.4 M | 64.4 M |
| Asynchronous conventional | 45.4 M | 134.0 M |
| Batch sparse | 76.5 M | 75.5 M |
| Batch conventional (dense) | 321.2 M | 321.2 M |

For a single-event update, asynchronous sparse processing touches about 15 times fewer sites than
dense batch processing. The advantage shrinks to about 5 times at 100 events per update.

## 6. Folder contents

| Path | Contents |
|---|---|
| [notebooks/rpg_asynet_ncars_30pct.ipynb](notebooks/rpg_asynet_ncars_30pct.ipynb) | Full Colab pipeline: environment, dataset subset, training, unit tests, FLOPs, artifact audit |
| [configs/](configs/) | YAML configs for the sparse and dense runs |
| [patches/](patches/) | Compatibility patch and the upstream commit used |
| `outputs/task1_classification/ncars_30pct/` | Training logs, TensorBoard events, checkpoints, test metrics (JSON) |
| `outputs/task1_classification/flops_eval/` | FLOPs and active-site measurements for 1 and 100 events per update |
| `outputs/task1_classification/unit_tests/` | Unit test log |
| [outputs/reproduction_manifest_ncars_30pct.json](outputs/reproduction_manifest_ncars_30pct.json) | Machine-readable list of all saved artifacts |

## Reference

Messikommer, N., Gehrig, D., Loquercio, A. and Scaramuzza, D. (2020) *Event-based Asynchronous
Sparse Convolutional Networks*. European Conference on Computer Vision (ECCV).
