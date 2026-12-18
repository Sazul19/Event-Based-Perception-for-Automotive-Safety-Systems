# Era 7: DAGr-S Event-RGB Detection (Reproduction)

**Model:** Deep Asynchronous Graph Neural Network, DAGr-S (Gehrig and Scaramuzza, Nature 2024)
**Task:** Low-latency event-RGB object detection on a DSEC demonstration sequence
**Contributor:** *(Himansa / 2330903)*

## 1. Summary

The official DAGr implementation and the authors' pretrained DAGr-S checkpoint were run end to end in Google Colab on the DSEC demonstration sequence `zurich_city_13_b`. The pipeline covers environment construction, checkpoint and data integrity verification, asynchronous event-RGB inference, export of detections, and generation of visualisation frames and a video.

| Output | Value |
|---|---|
| Sequence | `zurich_city_13_b` (DSEC demonstration fragment) |
| Inter-frame inference steps | 10 |
| Detections exported | 2,089 |
| Visualisation frames | 195 (about 1.95 s of event time) |
| Video | assembled from the 195 frames (MP4) |
| Published result (reference) | 41.9% mAP, DSEC-Detection test set, ResNet-50 backbone |
| Reproduced result | **Not evaluated** (inference-only, see Section 2) |

## 2. Why quantitative evaluation was not run

This run is a **qualitative, inference-only reproduction**, and it makes no claim to reproduce the paper's 41.9% mAP. The reasons are:

1. **The official demo is inference-only.** The repository's demonstration command runs with `--no_eval`. It produces detections and visualisations, and it does not compute COCO-style metrics.
2. **A fair mAP needs the full labelled benchmark.** The paper's figure comes from the complete DSEC-Detection test set, evaluated in the benchmark's protocol (one image plus 50 ms of events, predicting the next frame). Scoring a single unlabelled demonstration fragment would not be comparable to 41.9%, and a number computed that way would be misleading.
3. **The full evaluation is beyond the Colab T4 budget.** It needs the complete DSEC-Detection data on persistent storage plus additional preprocessing, and it runs for a long time on a T4 session.

The notebook contains an optional evaluation section (`RUN_DSEC_EVAL`, switched off by default, with `full_test` and `test_subset` scopes) for anyone with the data and compute. A subset run would be a partial result and not comparable to the published number.

**What the run does establish:** the pretrained multi-modal pipeline executes correctly on real automotive event and image data, with verified artifacts, and produces plausible detections.
**What it does not establish:** benchmark accuracy, latency measurements or real-world safety reliability.

## 3. What this implementation demonstrates

Era 7 represents asynchronous graph-based processing and event-RGB fusion. DAGr updates a graph of events incrementally and fuses it with a conventional camera stream, so detections can be produced between frames. This addresses limitations of frame-only sensing during fast motion and difficult lighting, which the earlier eras (classification, frame-style detectors, recurrent transformers) do not handle.

## 4. Environment

| Item | Value |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Python | 3.8.20 (micromamba environment) |
| PyTorch / torchvision | 1.11.0+cu113 / 0.12.0+cu113 |
| PyTorch Geometric | 2.2.0 (torch-scatter 2.0.9, torch-sparse 0.6.15, torch-cluster 1.6.0, torch-spline-conv 1.2.1) |
| NumPy | 1.23.5 |
| CUDA toolkit | 11.3 |
| Official repository | https://github.com/uzh-rpg/dagr, commit `0b1d3170bb47827d02036fb1e05a19f9d7dd3241` |
| Dependencies pinned | detectron2 `32bd159`, YOLOX `618fd8c`, dsec-det `81e381d` |
| Checkpoint | `dagr_s_50.pth`, SHA-256 `1f9d0b7e408e2abd70aa014ab38073caa7a9019abf27d68240e24a3440678b17` |
| Demo data | DSEC fragment zip, SHA-256 `ced69ff076f0af493290339179b900f90f1100f7839437237215351cc9db28bf` |
| Configuration | `dagr-s-dsec.yaml`, ResNet-50 image backbone, image branch enabled |

The old Python 3.8 / PyTorch 1.11 stack is incompatible with Colab's default environment, so a separate micromamba environment was built.

## 5. Pipeline (what the notebook does)

1. Mount Google Drive for persistent storage.
2. Build the isolated Python 3.8 / PyTorch 1.11 / CUDA 11.3 environment.
3. Clone the official repository and its pinned dependencies, and record the commits.
4. Download the pretrained checkpoint and demo fragment, and verify their SHA-256 checksums.
5. Run the asynchronous inference demo with 10 inter-frame steps and `--no_eval`.
6. Export detections, render the 195 visualisation frames and assemble the MP4.
7. Save logs, checksums and run records.

## 6. Example outputs

Four representative frames from the 195 generated (the full sequence is kept on Drive).

| | |
|---|---|
| ![frame 10](DAGr_Reproduction/DAGr_Reproduction/results/samples/000010.png) | ![frame 50](DAGr_Reproduction/DAGr_Reproduction/results/samples/000050.png) |
| ![frame 100](DAGr_Reproduction/DAGr_Reproduction/results/samples/000100.png) | ![frame 150](DAGr_Reproduction/DAGr_Reproduction/results/samples/000150.png) |

## 7. Key findings

1. **The full pretrained pipeline runs end to end on real driving data.** From a verified checkpoint and verified demo data, the model produced 2,089 detections across 195 visualisation steps (about 10.7 per step) on the `zurich_city_13_b` sequence.
2. **Several detection updates per camera frame.** The 195 steps cover about 1.95 s of event time and 41 camera images, so the detector updates repeatedly between frames, which is the behaviour that gives DAGr its low-latency design. Latency itself was not measured here.
3. **Event and image data are fused in a single graph.** The ResNet-50 image branch and the event graph were both active in the run, showing the event-RGB approach working on automotive data rather than events alone.
4. **A legacy stack can still be made to work.** DAGr needs Python 3.8, PyTorch 1.11 and CUDA 11.3, which clash with current Colab images. An isolated micromamba environment, plus visualisation and spline-convolution memory adjustments for the T4, made the run possible.
5. **Every artifact is traceable.** Repository commits, dependency commits, the checkpoint and the demo data are all pinned, and the checkpoint and data carry SHA-256 checksums, so the run can be repeated and checked.

## 8. Deviations from the official code

- The **visualisation workflow** was adjusted to run in the Colab environment.
- **Spline-convolution memory handling** was adjusted to fit within the T4's GPU memory.
- The model, weights and configuration were not modified.

## 9. Limitations

- One demonstration sequence only, with no quantitative benchmark (Section 2).
- The experiment does not measure latency, so the paper's low-latency claims are not tested here.
- Safety reliability under adverse conditions is not assessed.
- The old dependency stack limits reuse on current Colab images.

## 10. Repository contents

```
era7/
├── README.md
├── DAGr_Nature2024_Reproduction_Executed.ipynb   # fully executed notebook with outputs
└── DAGr_Reproduction/DAGr_Reproduction/
    ├── metadata/
    │   ├── reproduction_record.json              # commits, versions, run settings
    │   ├── artifact_sha256.json                  # checksums of checkpoint and demo data
    │   ├── dagr_repository_commit.txt            # exact repository commit
    │   └── coursework_task5_dagr_evidence.json   # summary of Task 5 evidence
    └── results/
        ├── demo_inference_stdout.log             # inference log
        └── samples/                              # four representative frames
```

## 11. Not committed (and why)

| File | Reason |
|---|---|
| `dagr_s_50.pth` | Large checkpoint. Re-downloadable, with the SHA-256 above for verification. |
| Demo data zip and caches | Large and re-downloadable. |
| Remaining visualisation frames (191) and MP4 | Bulk outputs kept on Drive. Four samples are shown above. |
| Raw detections array | Large, and regenerated by the notebook. |

## 12. How to reproduce

1. Open `DAGr_Nature2024_Reproduction_Executed.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Run the cells in order. Environment setup takes the longest.
3. Compare your `demo_inference_stdout.log` and checksums with the committed ones.

## 13. References

- Gehrig, D. and Scaramuzza, D. (2024) 'Low-latency automotive vision with event cameras', *Nature*, 629, pp. 1034-1040. https://doi.org/10.1038/s41586-024-07409-w
- Official code: https://github.com/uzh-rpg/dagr
- Gehrig, M. et al. (2021) 'DSEC: A Stereo Event Camera Dataset for Driving Scenarios', *IEEE Robotics and Automation Letters*.
