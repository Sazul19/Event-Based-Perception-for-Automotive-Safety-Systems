# N-Cars Classification Reproduction Using RPG-ASynet

This project documents a notebook-based experiment using the official [UZH-RPG `rpg_asynet` repository](https://github.com/uzh-rpg/rpg_asynet). The experiment focuses on binary event-based classification on a deterministic, class-stratified 30% subset of the N-Cars dataset.

**Scope:** This is a partial reproduction of the N-Cars classification experiment. It does not reproduce every dataset, task, event representation, or benchmark reported in the original paper.

## 1. Work covered

This notebook, `era3_rpg_asynet_ncars_30pct.ipynb`, contains the following workflow:

- Clones the official RPG-ASynet repository into a Google Drive workspace.
- Creates or restores a Python 3.7 environment and builds the required sparse and asynchronous C++ extensions.
- Selects and converts a deterministic 30% class-stratified subset of N-Cars.
- Trains the Sparse VGG13 model (`fb_sparse_vgg`) and Dense VGG13 baseline (`dense_vgg`) using histogram event representations.
- Runs the three layer-level asynchronous-versus-synchronous equivalence test modules.
- Runs the repository FLOPs evaluation for 1-event and 100-event updates, using 100 samples per evaluation.
- Evaluates selected Sparse VGG13 and Dense VGG13 checkpoints on the held-out test split.
- Opens TensorBoard logs and audits saved experiment artifacts.

The notebook does not introduce a new network architecture. It adapts the original code for the Colab environment and runs a limited N-Cars experiment.

## 2. Dataset preparation

### Dataset and sampling procedure

The experiment uses the N-Cars event-based classification dataset, with two classes: `no_car` and `car`.

A deterministic 30% sample is selected separately by class and original split. The selected training portion is then divided into training and validation subsets. The original test split is also sampled at 30% and kept as the held-out test set.

| Setting | Value |
|---|---:|
| Dataset | N-Cars |
| Sampling fraction | 30% |
| Random seed | 42 |
| Validation fraction | 10% of selected training data |
| Classes | `no_car`, `car` |
| Event representation used for training | `histogram` (2 channels) |
| Input resolution | 100 × 120 |
| Configured event-window parameter (`nr_events_window`) | 25,000 events |

### Converted sample counts

The notebook reports the following counts:

| Split | Samples |
|---|---:|
| Training | 4,165 |
| Validation | 462 |
| Test | 2,582 |
| **Total** | **7,209** |

The notebook reports that all 7,209 selected samples were converted and that zero selected files were skipped. Each converted sample contains `events.txt` and `is_car.txt`. The value 25,000 is the configured event-window parameter; it should not be read as proof that every original clip contains exactly 25,000 events.

The converted dataset is cached as `data_ncars_30pct.tar` in Google Drive and extracted to the Colab local disk for experiment runs. The notebook reports 24,029 raw `.dat` files as the source population considered during preparation.

## 3. Environment and training configuration

### Recorded environment

The notebook sets up the environment in Google Colab and records the following software and hardware details:

| Component | Recorded setup |
|---|---|
| Python | 3.7 |
| PyTorch | 1.10.2+cu113 |
| Torchvision | 0.11.3+cu113 |
| GPU | NVIDIA Tesla T4 |
| `pybind11` | 2.13.6 |
| SparseConvNet | 0.2 |
| Eigen | 3.4.0-rc1 (with a 3.4.0 fallback in the build procedure) |
| CUDA toolkit | The setup code can install CUDA 11.8 for extension compilation if a rebuild is needed; the recorded cell reports that SparseConvNet and both ASyNet extensions were already installed and skips rebuilding them. |
| Event representation extension | `event_representations` |
| Asynchronous sparse extension | `async_sparse` |

The notebook configures GCC 10 for C++/CUDA builds. PyTorch is the CUDA 11.3 (`cu113`) build, while the setup code can provision a CUDA 11.8 compiler toolkit if needed. In the recorded run, SparseConvNet, `event_representations`, and `async_sparse` were already installed, so rebuilding was skipped. The Colab host reports driver CUDA 13.0. These are separate version labels (PyTorch runtime, optional build toolkit, and host driver).

### Models

Two VGG13-based models are configured:

| Configuration name | Model |
|---|---|
| `fb_sparse_vgg` | Sparse VGG13 |
| `dense_vgg` | Dense VGG13 baseline |

### Training parameters

| Parameter | Value |
|---|---:|
| Event representation | Histogram (2 channels) |
| Batch size | 32 |
| Initial learning rate | 0.0001 |
| Configured epochs | 10 |
| CPU workers | 2 |
| GPU device | 0 |

The upstream trainer uses `epoch_step` as an epoch counter: it increments once after each training epoch, and checkpoint files store this value in the `epoch` field. Therefore, `model_step_5.pth` refers to epoch 5, not mini-batch iteration 5. The learning-rate scheduler is also stepped once per epoch. The schedule settings remain at the upstream defaults (`steps_lr: [500, 1000, 1500]`, `factor_lr: 0.1`), so none of these milestones is reached in the recorded runs. The logged learning rate remains 0.0001.

**Resume and checkpoint behaviour:** The Sparse VGG13 training run shown in the notebook resumes from `20261216-153425/checkpoints/model_step_0.pth`. The Dense VGG13 run starts without a resumed checkpoint. In the upstream Dense VGG training loop, validation and checkpoint saving occur at epoch-step 0 before the first training epoch; the next scheduled validation is at step 50. The recorded Dense run does not reach that validation point, so its selected `model_step_0.pth` is an initial-validation checkpoint, not a checkpoint saved after the displayed training epochs. The held-out evaluation uses Sparse VGG13 `model_step_5.pth` from `20261216-161841` and Dense VGG13 `model_step_0.pth` from `20261216-162730`. These checkpoints are not comparable training stages.

## 4. Colab compatibility adjustments

The notebook makes targeted changes to run the original repository in the selected Colab environment:

- Adds an `ASYNET_MAX_EPOCHS` environment-variable control in `training/trainer.py`, allowing the training helper to stop at the epoch count specified in the YAML configuration.
- Changes tensor reshaping from `.view()` to `.reshape()` in `layers/max_pool.py` and `models/dense_VGG.py` where required by the notebook's execution path.
- Rewrites the staged `async_sparse_py/CMakeLists.txt` build configuration under `/content/asynet_build/`, including a CMake minimum-version declaration and removal of the `pybind11::embed` link target.
- Creates `/content/asynet_shim/sitecustomize.py` containing `import distutils.version` and adds the shim to `PYTHONPATH` when launching repository commands.
- Uses a `find_latest_checkpoint()` helper that parses checkpoint step numbers and uses modification time as a secondary ordering key, rather than relying only on timestamp-folder ordering.
- Builds extensions with the selected compiler and CUDA toolkit setup, and keeps backup copies of source files before applicable patches.

These are environment and execution workarounds. These are not changes to the ASyNet network architecture.

## 5. Layer-level unit tests

The notebook runs the following command:

```bash
python -m unittest discover -s unittests/ -p 'sparse_[cm]*_test.py' -v
```

This pattern selects three test modules:

- `sparse_conv2D_test.py`
- `sparse_conv2D_cpp_test.py`
- `sparse_max_pooling_test.py`

The final test block recorded in the notebook reports:

```text
Ran 12 tests in 98.307s

OK
```

The `sparse_VGG_test.py` test is not included in this N-Cars test command. The notebook explains that it contains hard-coded N-Caltech101 model and dataset paths that were not adapted for this experiment.

The shared `unittest_results.log` may contain appended output from more than one execution. The 12-test result above refers to the final N-Cars layer-level test run, not every historical entry that may be present in that log.

## 6. Held-out test evaluation

The notebook creates and runs a separate evaluation script, `eval_ncars_test.py`. It evaluates the selected checkpoints on the held-out N-Cars test split of 2,582 samples and writes the results to:

- `test_metrics_sparse_histogram.json`
- `test_metrics_dense_histogram.json`

The metrics below are the values recorded by the notebook.

### Recorded metrics

| Metric | Sparse VGG13 (`fb_sparse_vgg`) | Dense VGG13 (`dense_vgg`) |
|---|---:|---:|
| Accuracy | 0.8606 | 0.4892 |
| Car precision | 0.8291 | 0.0000 |
| Car recall | 0.9158 | 0.0000 |
| Car F1-score | 0.8703 | 0.0000 |
| ROC-AUC | 0.9482 | 0.6047 |
| Total evaluation time | 31.47 s | 29.89 s |
| Time per sample | 12.19 ms | 11.58 ms |

### Confusion matrices

The confusion-matrix values use `no_car` as the negative class and `car` as the positive class.

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Sparse VGG13 | 1,014 | 249 | 111 | 1,208 |
| Dense VGG13 | 1,263 | 0 | 1,319 | 0 |

The Dense VGG13 checkpoint predicted `no_car` for every test sample. Its accuracy of 0.4892 is therefore the proportion of `no_car` samples in this test split, not evidence of useful car detection. Its recall and F1-score are zero. The evaluation script uses a denominator guard (`max(1, tp + fp)`) for precision, so it reports 0.0000 when the model makes no positive predictions; mathematically, the precision ratio has a zero denominator in this case.

**Checkpoint comparability limitation:** The Sparse VGG13 result uses `model_step_5.pth` (epoch 5) from the `20261216-161841` run. The Dense VGG13 result uses `model_step_0.pth` from `20261216-162730`. The upstream Dense loop validates at step 0 before the first training epoch and next validates at step 50; the selected Dense checkpoint is therefore the initial-validation checkpoint. These metrics must not be interpreted as a controlled comparison between equally trained models.

**Timing interpretation:** The timer surrounds `trainer.validationEpoch()` and synchronizes CUDA before and after it. It measures the batched histogram validation pass, including data-loader iteration and model execution, but excludes checkpoint loading and model construction. It does not measure asynchronous event-by-event inference. Sparse execution may also include framework and sparse-operation overhead, so these timings are not a direct measure of the latency of the original asynchronous processing regime.

## 7. FLOPs evaluation

The notebook runs the original `evaluation.sliding_window_flops` module using the N-Cars 30% histogram configuration.

| Parameter | Value |
|---|---:|
| Dataset configuration | N-Cars 30% subset |
| Representation | Histogram |
| Update sizes | 1 event and 100 events |
| Samples per evaluation | 100 |
| Upstream default sample count | 500 |

The four processing modes use the original repository terminology:

- Asynchronous Sparse Conv
- Asynchronous Conv
- Sparse Conv
- Standard Conv

The notebook saves `.npy` outputs and a `flops_eval.log` for each update-size folder. The upstream script uses the filename prefix `NCaltech_FLOPs` even with the N-Cars configuration; this inherited name does not mean those runs used N-Caltech101. The workspace manifest counts 412 files across the FLOPs output area, while the supplied audit identifies 206 in the two N-Cars 30% folders. The notebook's printed listing is truncated and the manifest JSON was not attached, so the identity and purpose of every additional file are not asserted here.

The notebook does not provide a single consolidated, validated FLOPs comparison suitable for claiming a final N-Cars speed-up. The saved arrays should be analysed with their run dimensions and processing-mode ordering before reporting a comparative figure.

## 8. TensorBoard and saved artifacts

The notebook finds five TensorBoard event files under the N-Cars experiment output directory. Their timestamped folders are `sparse_histogram/20261216-153425`, `sparse_histogram/20261216-153539`, `sparse_histogram/20261216-161841`, `dense_histogram/20261216-154436`, and `dense_histogram/20261216-162730`. It reads scalar tags from these runs and reports the following tags where scalar data is present:

- `Training/Training_Loss`
- `Training/Training_Accuracy`
- `Training/Learning_Rate`
- `Validation/Validation_Loss`
- `Validation/Validation_Accuracy`

Thus, both training and validation loss and accuracy scalars are present in the inspected TensorBoard runs. The number of logged validation points differs between runs; these should not be treated as complete, equal-length learning curves.

### Workspace structure

The notebook creates the following main workspace structure in Google Drive. The evaluation script is written to the temporary Colab path `/content/eval_ncars_test.py`; it is not shown as a persistent file in the Drive tree below.

```text
MyDrive/
└── rpg_asynet_workspace/
    ├── notebooks/
    ├── repo/
    │   └── rpg_asynet/
    ├── env_cache/
    ├── configs/
    ├── data/
    │   └── data_ncars_30pct.tar
    └── outputs/
        ├── raw_logs/
        ├── task1_classification/
        │   ├── ncars_30pct/
        │   │   ├── sparse_histogram/
        │   │   │   └── <timestamp>/checkpoints/
        │   │   ├── dense_histogram/
        │   │   │   └── <timestamp>/checkpoints/
        │   │   ├── train_sparse_histogram.log
        │   │   ├── train_dense_histogram.log
        │   │   ├── test_metrics_sparse_histogram.json
        │   │   └── test_metrics_dense_histogram.json
        │   ├── flops_eval/
        │   │   ├── ncars_30pct_histogram_1ev/
        │   │   └── ncars_30pct_histogram_100ev/
        │   └── unit_tests/
        │       └── unittest_results.log
        └── reproduction_manifest_ncars_30pct.json
```

### Artifact inventory: interpret counts carefully

The manifest output reports 10 YAML files, 6 checkpoint files, 412 FLOPs output files, and 1 unit-test log in the inspected workspace. These are workspace-level inventory counts and should not all be attributed to the N-Cars 30% experiment.

The workspace manifest reports:

| Artifact | Workspace count | N-Cars 30% subset |
|---|---:|---:|
| YAML configuration files | 10 | 2 |
| FLOPs output files | 412 | 206 |
| Checkpoints | 6 | 6 |
| Unit-test log files | 1 | 1 |

The two N-Cars configuration files are `task1_cls_ncars_30pct_sparse.yaml` and `task1_cls_ncars_30pct_dense.yaml`. The other configuration files belong to other repository tasks or dataset configurations. The 206 N-Cars FLOPs files are in the 1-event and 100-event N-Cars histogram evaluation folders; the remaining FLOPs files are not part of those two N-Cars folders. The manifest reports six checkpoint files across four timestamped run folders. The notebook shows five timestamped TensorBoard event-file folders; an event file does not prove that the same folder contains a saved checkpoint. The notebook does not print a complete checkpoint-path inventory, so the full six-file distribution should be confirmed from the manifest before publishing a per-run breakdown.

## 9. Running the notebook

The experiment is designed for Google Colab.

1. Open the notebook file `era3_rpg_asynet_ncars_30pct.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Mount Google Drive when prompted.
4. Place the N-Cars `.zip` or `.7z` archive in Google Drive. If automatic discovery does not find it, set `NCARS_ARCHIVE_OVERRIDE` in the dataset-preparation cell to the archive path.
5. Run the notebook cells in order. Section 0 prepares the repository and environment. Section 1 prepares the subset, generates the YAML files, trains the models, runs the unit tests and FLOPs evaluation, and evaluates the selected checkpoints. Section 2 inspects TensorBoard and saved artifacts.

The notebook generates these N-Cars experiment configurations:

```text
task1_cls_ncars_30pct_sparse.yaml
task1_cls_ncars_30pct_dense.yaml
```

Training is launched through the original repository's `train.py` entry point.

## 10. Scope and limitations

The work documented here is limited to N-Cars binary classification on a 30% stratified subset using histogram event representations.

The notebook does not document completed experiments for:

- Full-dataset N-Cars classification.
- N-Cars classification using the `event_queue` representation.
- N-Caltech101 classification.
- N-Caltech101 object detection.
- Prophesee Gen1 Automotive object detection.
- The full original repository test suite, including an N-Cars-adapted `sparse_VGG_test.py` test.

The training budget is 10 configured epochs. The learning-rate schedule milestones are not reached in the recorded runs, so the learning rate remains at 0.0001. The FLOPs evaluation uses 100 samples rather than the upstream command's default of 500. The selected Sparse and Dense test checkpoints are from different training stages. These limitations should be considered when interpreting the metrics and computational results.

## 11. Original repository, paper, and citation

This work is based on the official implementation:

- Repository: https://github.com/uzh-rpg/rpg_asynet
- Paper: [Event-based Asynchronous Sparse Convolutional Networks (ECCV 2020)](https://rpg.ifi.uzh.ch/docs/ECCV20_Messikommer.pdf)
- arXiv: https://arxiv.org/abs/2003.09148

If you use the original ASyNet implementation, cite the original paper:

```bibtex
@InProceedings{Messikommer20eccv,
  author        = {Nico Messikommer and Daniel Gehrig and Antonio Loquercio and Davide Scaramuzza},
  title         = {Event-based Asynchronous Sparse Convolutional Networks},
  journal       = {European Conference on Computer Vision (ECCV)},
  url           = {https://rpg.ifi.uzh.ch/docs/ECCV20_Messikommer.pdf},
  year          = 2020
}
```

The upstream repository is distributed under the GPL-3.0 license. Retain the original license and attribution when redistributing the upstream code or modifications.
