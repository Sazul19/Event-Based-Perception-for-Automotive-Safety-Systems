# Changes to the original code

Base: <https://github.com/uzh-rpg/rpg_event_representation_learning>, commit
`0c265e6e0858b7c749a81d9267781b8c92bdb23f` (17 Feb 2021), MIT licence (`LICENSE` kept).
Original target: Python 3.7, CUDA 10, torch 1.1.0, torchvision 0.3.0.
Tested here with: Python 3.12, torch 2.15.0, torchvision 0.29.2 (CPU), numpy 2.5.4.

In the source, changed or added lines are marked with comments starting with `[port]`
(needed to run on a current stack, or a bug fix) or `[added]` (new functionality).
Running `diff -ru` against the upstream commit shows every change.

The learnable EST itself (`ValueLayer`, `QuantizationLayer` in `utils/models.py`) is
unchanged apart from how its initial weights file is loaded (item 1) and the handling of
samples without events (items 16-17); on normal inputs its output is bit-identical to upstream.

## A. Porting to Python 3.10+ / current PyTorch

| # | File | Change | Why |
|---|------|--------|-----|
| 1 | `utils/models.py` | `torch.load(path)` -> `torch.load(path, weights_only=True)` for `trilinear_init.pth` | Since PyTorch 2.6 `weights_only=True` is the default and explicit is clearer; the file only holds tensors, so this is also the safe way to load it. Values are unchanged. |
| 2 | `utils/models.py` | `resnet34(pretrained=True)` -> `resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)` | `pretrained=` was deprecated in torchvision 0.13 and later removed. `IMAGENET1K_V1` are the same weights the old call loaded. |
| 3 | `testing.py` | `from loader import ...` etc. -> `from utils.loader import ...` | The upstream imports fail: the modules are in `utils/`. |
| 4 | `main.py`, `testing.py` | `--pin_memory` parsed with `str2bool` instead of `type=bool` | With `type=bool`, argparse turns any string, including `"False"`, into `True`. |
| 5 | `requirements.txt` | Replaced the pinned cu100 / cp37 wheel URLs (torch 1.1.0, torchvision 0.3.0, `tb-nightly`, `future`) with lower bounds: `torch>=2.1`, `torchvision>=0.16`, `numpy`, `tqdm`, `tensorboard`, `matplotlib` | The old wheels exist only for Python 3.7 / CUDA 10. Lower bounds mean Colab's pre-installed CUDA build of torch is used instead of downloading another. `future` (a Python 2 compatibility package) is not used by the code. `matplotlib` is needed for the plots. |

## B. Bug fixes and changes needed for N-Cars

| # | File | Change | Why |
|---|------|--------|-----|
| 6 | `utils/dataset.py` | `sorted(listdir(...))` for class folders and files | `os.listdir` order is arbitrary. Without sorting, the class -> label mapping can differ between the training, validation and test folders, and the file order (hence the seeded shuffling) can differ between machines. |
| 7 | `utils/dataset.py` | New `resolution` argument passed to the augmentations (default `(180, 240)` as before) | Upstream hard-coded N-Caltech101's 180 x 240. For N-Cars (100 x 120) this let shifted events fall outside the sensor, and their flat index `x + W*y` then wrote them into wrong pixels. |
| 8 | `main.py` | Number of classes taken from the data (`len(training_dataset.classes)`); the network is built from `--num_bins`, `--sensor_height`, `--sensor_width` | Upstream used `Classifier()` defaults: 101 classes and 180 x 240 (N-Caltech101). N-Cars has 2 classes and 100 x 120 pixels. |
| 9 | `main.py` | Each epoch now trains first, then validates (upstream: validate, then train) | Upstream never validated the model after the final training epoch, so the last epoch could never be selected. The lr schedule is unchanged: halved after epochs 10, 20, ... |
| 10 | `main.py` | Best checkpoint chosen by highest **validation accuracy** (upstream: lowest validation loss) | Required by the experiment protocol. |
| 11 | `main.py` | Checkpoints written to `--log_dir` (upstream: hard-coded `log/`); `log_dir` is created if missing; the periodic checkpoint is named `checkpoint_epochNNN.pth` and `--save_every_n_epochs 0` turns it off | Upstream wrote to `log/` regardless of `--log_dir`, so runs overwrote each other. `run_all.sh` passes `0` to save disk space (about 85 MB per checkpoint). |
| 12 | `main.py`, `testing.py` | Loss and accuracy are averaged over samples (accumulated with `.item()`), not over batches | The per-batch mean over-weights a smaller last batch. Accumulating the loss tensors themselves also kept autograd history alive for the whole epoch. The test accuracy is now exactly `correct / total`. |
| 13 | `utils/loader.py` | Validation and test loaders iterate in a fixed order (`SequentialSampler`) | Upstream shuffled them too, which used the global random generator. |
| 14 | `main.py` | `create_image` pads the channels to a multiple of 3, and adds `1e-8` to the normalisation denominator | The TensorBoard visualisation assumed `C % 3 == 0`, which fails for the 2-channel histogram; the epsilon avoids 0/0 for empty images. |
| 15 | `testing.py` | The model is rebuilt from `model_kwargs` saved in the checkpoint (`pretrained=False`, since all weights come from the checkpoint); checks that the class folders match training; optional `--output` JSON | Upstream `Classifier()` defaults did not match N-Cars models. |
| 16 | `utils/models.py`, `main.py`, `testing.py`, `benchmark.py` | `Classifier.forward` and the representation layers take an optional `batch_size`; all callers pass the true number of samples (`len(labels)`) | Upstream read the batch size from the batch index of the last event, which is wrong when the last sample has no events. The random shift (up to ±20 px) can remove all events of a sample: 6 N-Cars training samples have all their events close to the border. Measured over all possible shifts, an emptied training sample is expected about 1.3 times in a 30-epoch run, and the chance of at least one is 72.5%. |
| 17 | `utils/models.py` (EST `QuantizationLayer`) | The per-sample timestamp normalisation skips samples without events and divides by `max(t).clamp(min=1e-12)`; the output buffer is created with `events.new_full` instead of `events[0].new_full` | Upstream `t[...].max()` raises an error for a sample with no events (so EST training would crash, item 16), and gives 0/0 = NaN if all events of a sample have t = 0. On normal batches the output is bit-identical to the upstream layer (checked). |

## C. Additions for the representation comparison

| # | File | Change |
|---|------|--------|
| 18 | `utils/representations.py` (new) | `EventHistogram`: per-pixel counts of negative and positive events, output 2 x H x W, no parameters. `VoxelGrid`: Zhu et al. (CVPR 2019) voxel grid, polarity-signed, timestamps normalised per sample to [0, C-1] and linearly interpolated into the two neighbouring of C = 9 bins, output 9 x H x W, no parameters. Both use the same `[N, 5]` event input as the upstream EST layer and handle samples without events. Checked against a naive per-event loop on real N-Cars samples. |
| 19 | `utils/models.py` | `Classifier(..., representation="est")` with `REPRESENTATIONS = ("histogram", "voxel", "est")`. The chosen layer is stored as `self.quantization_layer` for all three, so `forward()` is unchanged. The ResNet-34 is identical for all three except the number of input channels of `conv1` (2 / 9 / 18), which upstream already replaced with a randomly initialised layer. |
| 20 | `main.py` | New options: `--representation`, `--seed`, `--lr`, `--lr_decay`, `--lr_decay_every_n_epochs`, `--num_bins`, `--sensor_height`, `--sensor_width`, `--resume`. Defaults reproduce the upstream behaviour (lr 1e-4, x0.5 every 10 epochs, 9 bins, 180 x 240). |
| 21 | `main.py` | Seeding moved from module import (hard-coded 1) to `seed_everything(--seed)`: seeds `random`, `numpy` and `torch` (all devices), and sets `cudnn.deterministic = True`, `cudnn.benchmark = False`. |
| 22 | `utils/loader.py` | The training loader has its own `torch.Generator` seeded with `--seed`. It drives the shuffling and the per-worker numpy seeds, so all three representations see the same batches and augmentations regardless of how many random numbers model initialisation used. |
| 23 | `main.py` | Each run writes `config.json` (all flags, model settings, dataset sizes, parameter counts, software versions, GPU name, command line), `history.csv` (per epoch: lr, train/val loss and accuracy, time, GPU), `train_summary.json` (status, best epoch, training time, parameters), and `last.pth` (full training state, written atomically every epoch). |
| 24 | `main.py` | `--resume true` continues from `last.pth`: model, optimiser, scheduler, all random number generator states and history. Verified on CPU: a run interrupted after epoch 1 and resumed gives exactly the same per-epoch numbers as an uninterrupted run. |
| 25 | `benchmark.py` (new) | Per-sample latency at batch size 1, split into representation time (`model.quantization_layer`) and network time (crop and resize + ResNet-34). Uses `time.perf_counter` with `torch.cuda.synchronize()` before and after each stage, and 50 untimed warm-up samples, then times the rest of the test set. Not timed: file loading, collation, copy to GPU. Also reports the number of trainable parameters and the GPU name. |
| 26 | `prepare_ncars.py` (new) | The preprocessed N-Cars zip has only `train/` and `test/`. This script holds out a fixed, class-stratified 10% of `train/` as validation (list stored in `splits/ncars_validation_files.txt`), creates `training/ validation/ testing/` folders of symbolic links, and prints the split sizes. |
| 27 | `summarize_results.py` (new) | Builds `results.csv`, `accuracy_vs_latency.png`, `training_curves.png`, `README_results.md` and `configs/` from the run folders. It only reports values found in the run outputs; missing or incomplete runs are labelled as such. |
| 28 | `run_all.sh` (new) | Single entry point: download (with SHA-256 check), split, then train / test / benchmark all three representations with identical hyper-parameters, then summarise. `--sanity` runs 2 epochs into `runs/sanity/` and `results_sanity/`. Re-running skips finished steps and resumes interrupted training. |
| 29 | `colab_run.ipynb` (new) | Runs `run_all.sh` on a Colab T4, keeping code, checkpoints and results on Google Drive. |
| 30 | `.gitignore` | Ignores `runs/` (checkpoints). |

## Known limitations (not changed)

- **Not bit-exact.** The seeds, data order, augmentations and initial weights are reproducible,
  but some floating-point sums are not done in a fixed order:
  - On GPU, `Tensor.put_(..., accumulate=True)`, used by all three representations, adds with
    atomic operations. Histogram counts are integers, so they are still exact; voxel-grid and
    EST values may differ in the last bits.
  - On CPU, the multithreaded backward pass of EST's per-event MLP is not bit-exact between
    runs (checked: exact with one thread). Histogram and voxel-grid training on CPU was exact.
  - Some CUDA backward kernels used by ResNet-34 are also non-deterministic (for example
    the backward pass of `AdaptiveAvgPool2d`), even with `cudnn.deterministic = True`.

  `torch.use_deterministic_algorithms(True)` was not enabled: several of these ops have no
  deterministic CUDA version.
- **Settings differ from the paper.** The hyper-parameters are the public code's defaults
  (Adam, lr 1e-4, batch size 4, lr halved every 10 epochs). Gehrig et al. report lr 1e-5,
  batch size 100 for N-Cars, and halving every 10,000 iterations.
