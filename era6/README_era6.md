# Era 6: RVT-Base on Gen1 (Reproduction)

**Model:** Recurrent Vision Transformer, RVT-Base (Gehrig and Scaramuzza, CVPR 2023)
**Task:** Event-based object detection on the Prophesee Gen1 automotive dataset
**Contributor:** *(Himansa / 2330903)*

## 1. Summary

The official RVT implementation and the authors' pretrained RVT-Base checkpoint were run end to end on the full Gen1 dataset in Google Colab. The pipeline covers dataset download and integrity verification, checkpoint verification, validation and test-set evaluation, and the saving of metrics, logs and a machine-readable run record.

| | Published | Reproduced | Difference |
|---|---|---|---|
| Gen1 test AP (COCO mAP@[.5:.95]) | 47.2% | **47.19%** | -0.01 points |
| Gen1 validation AP | not reported as a headline figure | 49.52% | n/a |

The published figure is compared against the **test** split only. The validation score is reported for completeness.

## 2. What this implementation demonstrates

Era 6 represents the recurrent-transformer stage of event-based perception. Unlike the earlier eras, which classify pre-cropped samples (HATS) or use frame-style spiking detectors (EMS-YOLO), RVT detects and classifies multiple road users directly from asynchronous event streams, carrying temporal state between time windows with convolutional LSTM cells and multi-stage attention.

## 3. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 (15,360 MiB), driver 580.82.07 |
| Python | 3.9.23 |
| PyTorch / torchvision | 2.0.0 / 0.15.0 |
| CUDA toolkit | 11.8 |
| PyTorch Lightning | 1.8.6 |
| Official repository | https://github.com/uzh-rpg/RVT, commit `b80f5683a6e2d5de65d4bde8105d796ccb50dbb1` |
| Checkpoint | official `rvt-b.ckpt` (about 223 MB), MD5 `839317907cb3a44bac1cecb7eefde6bf` |
| Dataset | preprocessed Gen1 (`gen1.tar`, 91.86 GiB archive) |

## 4. Pipeline (what the notebook does)

1. Mount Google Drive for persistent storage of the checkpoint and results.
2. Clone the official RVT repository and record the exact commit.
3. Build the Python 3.9 / PyTorch 2.0.0 / CUDA 11.8 environment.
4. Download the preprocessed Gen1 dataset and extract it to local Colab disk.
5. Verify dataset integrity: 11,785 extracted files, 91.83 GiB, archive CRC32 `5acab6f3`.
6. Download the official checkpoint and verify its MD5.
7. Run validation and test evaluation with batch size 8 and detection confidence threshold 0.001.
8. Save metrics CSVs, logs and `reproduction_record.json`.

## 5. Results

| Metric | Validation | Test |
|---|---|---|
| AP (mAP@[.5:.95]) | 49.52 | **47.19** |
| AP50 | 74.81 | 74.35 |
| AP75 | 53.31 | 48.97 |
| AP (large objects) | 54.50 | 49.20 |
| AP (medium objects) | 56.04 | 54.48 |
| AP (small objects) | 42.11 | 38.54 |

![RVT-Base Gen1 AP breakdown](RVT_Gen1_Reproduction/RVT_Gen1_Reproduction/results/samples/rvt_gen1_ap_breakdown.png)

On the test split, AP falls from 49.20 (large) to 38.54 (small). Small and distant road users are the weakest category, which matters for pedestrian detection in automotive safety.

## 6. Key findings

1. **Faithful reproduction.** The test AP of 47.19% is within 0.01 points of the published 47.2%, using the unmodified official code, the official checkpoint and a pinned commit. The result is reproducible on a single free-tier T4.
2. **Strong localisation at the standard threshold, harder at strict overlap.** AP50 is 74.35 on the test set but AP75 drops to 48.97, so the model finds most road users but placing tight boxes is where accuracy is lost.
3. **Object size is the main weakness.** Test AP is 54.48 for medium, 49.20 for large and only 38.54 for small objects, a gap of about 16 points between medium and small. Small objects correspond to distant pedestrians and vehicles, the cases that matter most for early warning.
4. **Validation and test splits behave consistently.** Validation AP (49.52) is higher than test AP (47.19), and the small-object ordering is the same on both splits, which suggests the test split is somewhat harder rather than a sign of a faulty run.
5. **Practical cost of event-based research.** Gen1 is 91.83 GiB across 11,785 files, so integrity checks, persistent checkpoint storage and disk management were as important as running the model. The run record captures commit, versions and checksums so it can be repeated.

## 7. Deviations from the official code

- **No source-code changes** were made to the RVT repository.
- MKL was pinned to 2024.0.0 to avoid a PyTorch import error in the Colab image.

## 8. Limitations

- Results are for the Gen1 benchmark only, with no adverse-weather, night-time or sensor-failure testing, so they do not establish safety reliability on their own.
- The pretrained checkpoint was evaluated, not retrained. Retraining on Gen1 needs far more compute and storage than a Colab T4 session provides.
- Hardware and software differ from the authors' setup, so tiny numerical differences are expected. The 0.01-point gap is well inside that range.

## 9. Repository contents

```
era6/
├── README.md
├── RVT_Gen1_Reproduction_Executed.ipynb        # fully executed notebook with outputs
└── RVT_Gen1_Reproduction/RVT_Gen1_Reproduction/results/
    ├── gen1_validation_metrics_1.csv           # validation metrics
    ├── gen1_validation_output.log              # validation run log
    ├── gen1_test_metrics_1.csv                 # test metrics
    ├── gen1_test_output.log                    # test run log
    └── reproduction_record.json                # commit, checksums, GPU, versions
```

## 10. Not committed (and why)

| File | Reason |
|---|---|
| `rvt-b.ckpt` (about 223 MB) | Over GitHub's file-size limit. Re-downloadable, with the MD5 above for verification. |
| Gen1 dataset (91.86 GiB) | Far too large. The notebook downloads and verifies it. |
| `wandb/`, caches | Generated at run time. |

## 11. How to reproduce

1. Open `RVT_Gen1_Reproduction_Executed.ipynb` in Google Colab and select a **T4 GPU** runtime.
2. Allow about 115 GB of free space for the dataset archive and its extracted files.
3. Run the cells in order. The notebook verifies the commit, the dataset and the checkpoint before evaluating.
4. Compare your `gen1_test_metrics_1.csv` with the one in `results/`.

## 12. References

- Gehrig, M. and Scaramuzza, D. (2023) 'Recurrent Vision Transformers for Object Detection with Event Cameras', *CVPR 2023*. https://github.com/uzh-rpg/RVT
- de Tournemire, P. et al. (2020) 'A Large Scale Event-based Detection Dataset for Automotive' (Gen1 dataset).
