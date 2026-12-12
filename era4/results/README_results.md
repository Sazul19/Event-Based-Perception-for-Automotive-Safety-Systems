# Era 4 reproduction: fixed vs. learned event representations on N-Cars

> **NOT RUN YET: no training has been done. The machine used to prepare this code has no GPU; run run_all.sh on a Colab T4 (see colab_run.ipynb). This file is regenerated automatically by run_all.sh.**

All numbers in the first two tables were produced by the code in this folder (`run_all.sh`) and are read from the run outputs by `summarize_results.py`. Published numbers are kept separately at the end.

## Run status

| Representation | Status | Epochs completed | Resumed after epoch(s) |
|---|---|---|---|
| Histogram (fixed) | not trained; test missing; benchmark missing | n/a / n/a | - |
| Voxel grid (fixed) | not trained; test missing; benchmark missing | n/a / n/a | - |
| EST (learned) | not trained; test missing; benchmark missing | n/a / n/a | - |

## Measured results (this reproduction)

Device used for timing: n/a. Timing: batch size 1, mean ± standard deviation over the timed test samples (n/a), after n/a warm-up iterations; timer: n/a. Data loading and the CPU-to-GPU copy of the events are not included.

| Representation | Input channels | Test accuracy | Best val. accuracy (epoch) | Representation time (ms) | Network time (ms) | Total (ms) | Trainable parameters (of which representation) | Training time (min) |
|---|---|---|---|---|---|---|---|---|
| Histogram (fixed) | 2 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Voxel grid (fixed) |  | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| EST (learned) |  | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Training time = wall-clock time of all epochs (training pass + validation pass), excluding testing and benchmarking. Raw values: `results.csv`.

![accuracy vs latency](accuracy_vs_latency.png)

![training curves](training_curves.png)

## Comparison (derived from the measured numbers above)

Fewer than two runs completed, so no comparison is made.

## Experimental setup

- Data: preprocessed N-Cars of Gehrig et al. (`N-Cars.zip`). It ships only `train/` and `test/`; a fixed, class-stratified 10% of `train/` is held out for validation (`splits/ncars_validation_files.txt`). The test split is used only once per model, after model selection.
- Classifier: ImageNet-pretrained ResNet-34; first convolution and final layer replaced (randomly initialised) for every representation, as in the original code.
- Training (identical for all three): seed n/a, n/a epochs, batch size n/a, Adam, learning rate n/a halved every n/a epochs, random shift (±20 px) and horizontal flip augmentation, same order of training batches and augmentations for every representation.
- Model selection: the epoch with the highest validation accuracy.
- Per-run configuration: `configs/<representation>.json`.

Split sizes:

```
N-Cars split sizes (number of samples)
split                 background        cars     total
------------------------------------------------------
original train/             7482        7940     15422
original test/              4211        4396      8607
------------------------------------------------------
training (used)             6734        7146     13880
validation (used)            748         794      1542
testing (used)              4211        4396      8607

Validation = 1542 files held out from original train/ (list: splits/ncars_validation_files.txt); the test split is unchanged.
```

## From the literature (not measured in this project)

These numbers are copied from publications and were **not** produced by this code. They used different training settings (Gehrig et al. report Adam with learning rate 1e-5, batch size 100 on N-Cars, and learning rate halved every 10,000 iterations, versus the public code's defaults used here) and possibly a different validation protocol, so they are not directly comparable to the table above.

| Method | N-Cars test accuracy | Source |
|---|---|---|
| HATS (linear SVM) | 0.902 | Sironi et al., CVPR 2018; figure as given in the project brief, and also listed as HATS [59] in Gehrig et al. 2019, Table 3 |
| EST, time-stamp measurement, learned kernel, ResNet-34 | 0.925 | Gehrig et al., ICCV 2019, Table 3 (p. 6), and Table 2 'learnt' row |
| Two-Channel Image (event count), ResNet-34 | 0.861 | Gehrig et al., ICCV 2019, Table 3 |
| Voxel Grid (polarity), ResNet-34 | 0.865 | Gehrig et al., ICCV 2019, Table 3 |

For timing, Gehrig et al. (Table 6) report 0.38 ms for EST generation (on a CPU, Intel i7 2.7 GHz) and 6.47 ms for ResNet-34 inference (GeForce RTX 2080 Ti); other hardware than ours.
