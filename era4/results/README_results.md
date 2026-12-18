# Era 4 reproduction: fixed vs. learned event representations on N-Cars

All numbers in the first two tables were produced by the code in this folder (`run_all.sh`) and are read from the run outputs by `summarize_results.py`. Published numbers are kept separately at the end.

## Run status

| Representation | Status | Epochs completed | Resumed after epoch(s) |
|---|---|---|---|
| Histogram (fixed) | completed | 30 / 30 | - |
| Voxel grid (fixed) | completed | 30 / 30 | 18 24 |
| EST (learned) | completed | 30 / 30 | - |

## Measured results (this reproduction)

Device used for timing: NVIDIA GeForce RTX 4050 Laptop GPU. Timing: batch size 1, mean ± standard deviation over the timed test samples (8557), after 50 warm-up iterations; timer: time.perf_counter with torch.cuda.synchronize(). Data loading and the CPU-to-GPU copy of the events are not included.

| Representation | Input channels | Test accuracy | Best val. accuracy (epoch) | Representation time (ms) | Network time (ms) | Total (ms) | Trainable parameters (of which representation) | Training time (min) |
|---|---|---|---|---|---|---|---|---|
| Histogram (fixed) | 2 | 93.11% (8014/8607) | 99.03% (29) | 0.487 ± 0.169 | 6.174 ± 0.664 | 6.661 | 21,282,562 (0) | 68.1 |
| Voxel grid (fixed) | 9 | 94.04% (8094/8607) | 98.90% (19) | 1.617 ± 0.580 | 6.313 ± 1.040 | 7.930 | 21,304,514 (0) | 68.7 |
| EST (learned) | 18 | 94.13% (8102/8607) | 99.16% (28) | 4.591 ± 0.725 | 5.898 ± 0.586 | 10.489 | 21,333,759 (1,021) | 84.8 |

Training time = wall-clock time of all epochs (training pass + validation pass), excluding testing and benchmarking. Raw values: `results.csv`.

![accuracy vs latency](accuracy_vs_latency.png)

![training curves](training_curves.png)

## Comparison (derived from the measured numbers above)

- Test accuracy, highest to lowest: EST (learned) 94.13%, Voxel grid (fixed) 94.04%, Histogram (fixed) 93.11%.
- The spread between the highest and lowest test accuracy is 1.02 percentage points on 8607 test samples.
- Total latency per sample, lowest to highest: Histogram (fixed) 6.661 ms, Voxel grid (fixed) 7.930 ms, EST (learned) 10.489 ms.
- Representation time as a share of total latency: Histogram (fixed) 7.3%, Voxel grid (fixed) 20.4%, EST (learned) 43.8%.
- Trainable parameters differ only in the first convolution (2, 9 or 18 input channels) and, for EST, the 1-30-30-1 kernel MLP: Histogram (fixed) 21,282,562, Voxel grid (fixed) 21,304,514, EST (learned) 21,333,759.
- Training time: Histogram (fixed) 68.1 min, Voxel grid (fixed) 68.7 min, EST (learned) 84.8 min.
- Each configuration was trained once (seed 1); differences between runs of the same configuration with other seeds were not measured.

## Experimental setup

- Data: preprocessed N-Cars of Gehrig et al. (`N-Cars.zip`). It ships only `train/` and `test/`; a fixed, class-stratified 10% of `train/` is held out for validation (`splits/ncars_validation_files.txt`). The test split is used only once per model, after model selection.
- Classifier: ImageNet-pretrained ResNet-34; first convolution and final layer replaced (randomly initialised) for every representation, as in the original code.
- Training (identical for all three): seed 1, 30 epochs, batch size 4, Adam, learning rate 0.0001 halved every 10 epochs, random shift (±20 px) and horizontal flip augmentation, same order of training batches and augmentations for every representation.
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
