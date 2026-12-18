# Era 2 – HATS (Histograms of Averaged Time Surfaces)

Reproduction of **HATS** (Sironi et al., 2018) for the Era 2 prototype of the group project
*Event-Based Perception for Automotive Safety Systems* (CM4604 Research Trends, Group 10).

Two Google Colab notebooks are provided, one per dataset:
`HATS_nmnist.ipynb` (N-MNIST, 10-digit classification) and
`HATS_ncars.ipynb` (N-CARS, car vs. background classification). Results are in Section 6.

HATS turns each event sample into a histogram of averaged time surfaces and classifies it with a
linear SVM. It classifies pre-cropped samples and does not localise objects.

---

## 1. What is (and is not) the original code

Both notebooks run the open-source implementation by Ottati:
<https://github.com/fabrizio-ottati/HATS> (`hats.py`, `encode_NMNIST.py`, `test_SVM.py`).

- `hats.py` (the HATS algorithm) is written to disk unchanged by a `%%writefile` cell.
- Everything else is a small wrapper around it. The changes are listed in Section 5.

For reference, the upstream repository README lists 98.34% on N-MNIST and 87.20% on N-CARS with the
same classifier; the original paper reports 99.1% and 90.2%.

---

## 2. Environment

- **Platform:** Google Colab, **CPU-only runtime** (no GPU is needed; HATS is NumPy code with a linear classifier).
- **Software (Colab defaults at the last check, December 2026):** Python 3.13, scikit-learn 1.6.1,
  NumPy 2.4.6, tonic 1.7.0, h5py 3.14.0, joblib 1.6.0, expelliarmus 1.1.12.
  Colab updates its defaults over time, so exact versions may differ on a later run.
- **Installed by the notebooks:**
  - N-MNIST: `pip install tonic h5py tqdm joblib expelliarmus`
  - N-CARS: `pip install h5py tqdm joblib expelliarmus py7zr`
- **Storage:** Google Drive is mounted; the dataset zips are read from **My Drive**, and the encoded
  `.hdf5` files are copied to `My Drive/hats_out/`.

---

## 3. Datasets

The datasets are not redistributed here. Obtain them from their original authors and place the zips
in the top level of My Drive.

### N-MNIST (Orchard et al., 2015)
- File: `N-MNIST.zip` (contains `Train.zip` and `Test.zip`; `.bin` event files in folders `0`–`9`).
- Size used: **60,000 training / 10,000 test** samples, sensor 34 × 34 × 2.

### N-CARS (Prophesee; Sironi et al., 2018)
- File: `NCARS.zip` (contains `Prophesee_Dataset_n_cars.7z`, extracted by the notebook with `py7zr`).
- Size used: **15,422 training** (7,482 background + 7,940 cars) and **8,607 test**
  (4,211 background + 4,396 cars) samples, 24,029 `.dat` files in total.
- Samples are 100 ms recordings, sensor 120 × 100 × 2. Label 1 = car, 0 = background.
- `.dat` files are read with `expelliarmus` (the reader that Tonic uses).

---

## 4. How to run

1. Put the dataset zip in the top level of Google Drive (`N-MNIST.zip` or `NCARS.zip`).
2. Open the notebook in Colab and choose **Runtime → Run all** (CPU runtime is enough).
3. Approve the Drive mount when asked.
4. The notebook runs six steps: install and mount → settings → write `hats.py` → unpack the dataset →
   encode with HATS → train and test the linear SVM → keep the encoded file.

Settings cell (both notebooks):
- `TRAIN_PER_CLASS`, `TEST_PER_CLASS`: samples per class. `None` uses the full dataset.
  Use small values (for example 1000 and 200) for a quick trial. A subset run is **not** comparable
  with the published number and must be labelled as a subset.
- `SAVE_TO_DRIVE`: copy the encoded `.hdf5` to `My Drive/hats_out/`.

The N-MNIST notebook saves a checkpoint to Drive about every 20 minutes (every 100 batches of 64),
so a disconnected session can be continued by running all cells again.

---

## 5. Parameters and changes to the original scripts

### HATS parameters

| | N-MNIST | N-CARS |
|---|---|---|
| Cell size K | 5 | 10 |
| Surface size (ρ) | 5 (ρ = 2) | 7 (ρ = 3) |
| Time constant τ | 1e11 µs | 1e9 µs |
| Temporal window | 100 ms | 100 ms |
| Denoising | `Denoise(filter_time=1e4)` (as in the repository) | none (neither the paper nor the repository gives a filter for N-CARS) |

The N-MNIST values are those of `encode_NMNIST.py`. The N-CARS values are from Table 5 of the HATS
paper's supplementary material, because N-CARS is not in the repository.

### Classifier
Normalizer followed by `SGDClassifier(loss="hinge", alpha=1/C, fit_intercept=False, max_iter=int(1e6), tol=1e-3)`,
random seed 32. C is tuned on a stratified 20% validation split of the training data, then the model is
refit on the full training set and tested once.

### Changes from the repository scripts
1. **`max_iter=int(1e6)`** instead of `1e6`: current scikit-learn rejects a float.
2. **Local dataset readers** (`LocalNMNIST`, `LocalNCARS`) replace Tonic's N-MNIST downloader, so the
   files are read from the Drive zip with no download or checksum.
3. **N-CARS support:** the `.7z` inside the zip is extracted with `py7zr`, `.dat` files are read with
   `expelliarmus`, and the N-CARS parameters are taken from the paper's supplementary material.
4. **Narrower search for C:** the repository default is 1e3 to 1e8. The notebooks use
   1e4 to 1e8 (N-CARS) and 1e7 to 1e9 (N-MNIST, centred on the value chosen in an earlier subset run) to save time.
5. **Resumable encoding** (N-MNIST notebook only): checkpoints to Drive.

---

## 6. Results

| Dataset | Train / test samples | Best C | Validation accuracy | **Test accuracy** | Published |
|---|---|---|---|---|---|
| N-MNIST | 60,000 / 10,000 | 1e7 | 98.14% | **98.23%** | 99.1% |
| N-CARS | 15,422 / 8,607 | 1e5 | 93.19% | **87.52%** | 90.2% |

- **N-CARS** validation accuracy by C: 91.57% (1e4), 93.19% (1e5), 91.44% (1e6), 91.02% (1e7), 91.09% (1e8).
- **N-MNIST** validation accuracy by C: 98.14% (1e7), 98.02% (1e8), 97.98% (1e9).
- The N-CARS result is about 2.7 points below the published value, possibly because of unspecified
  preprocessing and SVM training details. A separate run with a different linear SVM (LinearSVC)
  gave 87.07%; that run is not part of these notebooks.
- Both results remain well above the HOTS (62.4%) and HFirst (56.1%) N-CARS figures reported in the HATS paper.
- Each configuration was run once.

### Run time (Colab CPU)

| Dataset | Encoding time | Encoded file |
|---|---|---|
| N-MNIST (full) | 20,642 s (about 5.7 h) | 686 MB |
| N-CARS (full) | 7,099 s (about 2 h) | 1,130 MB |

---

## 7. Output files

- `My Drive/hats_out/nmnist_hats_60000_10000.hdf5`
- `My Drive/hats_out/ncars_hats.hdf5`

Each file holds `train` and `test` groups with `histograms` (float32) and `labels` (int32).
The Colab disk is wiped when the session ends, so keep the Drive copies.

---

## 8. References

- Sironi, A., Brambilla, M., Bourdis, N., Lagorce, X. and Benosman, R. (2018) 'HATS: Histograms of averaged time surfaces for robust event-based object classification', *CVPR*, pp. 1731–1740. doi:10.1109/CVPR.2018.00186.
- Orchard, G., Jayawant, A., Cohen, G. K. and Thakor, N. (2015) 'Converting static image datasets to spiking neuromorphic datasets using saccades', *Frontiers in Neuroscience*, 9, 437. doi:10.3389/fnins.2015.00437.
- Ottati, F. HATS (open-source implementation). <https://github.com/fabrizio-ottati/HATS>
