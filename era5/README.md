# Era 5 Implementation: EMS-YOLO (Spiking Neural Network Object Detector)

**Group 10, CM4604 Research Trends: Event-Based Perception for Automotive Safety Systems**
**Era 5: Spiking Neural Networks and Neuromorphic Algorithms**
**Author:** Tharushi Siribaddana

## Paper

Su, Q., Chou, Y., Hu, Y., Li, J., Mei, S., Zhang, Z. and Li, G. (2023) *Deep Directly-Trained Spiking Neural Networks for Object Detection*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV).

- Official code: https://github.com/BICLab/EMS-YOLO
- Code version used: commit `fbfc2ca` of the official repository.
- EMS-YOLO is the first deep spiking neural network (SNN) object detector trained directly with surrogate gradients rather than converted from an artificial neural network (ANN). It uses only a few time steps, whereas earlier converted spiking detectors needed thousands.

## Objective

To reproduce the paper's COCO detection result using the authors' official code and trained model, and to examine its performance on road users, particularly pedestrians.

## Setup

| Item | Value |
|---|---|
| Code | Official EMS-YOLO repository |
| Model | Authors' trained EMS-ResNet34 on COCO (`best.pt`) |
| Test data | COCO val2017: 5,000 images, 80 classes, 36,335 objects |
| Image size | 640 |
| Time steps | 5 (default in the released code) |
| Evaluation | Standard YOLO evaluation (conf 0.001, IoU 0.6) and the official COCO API (pycocotools) |
| Hardware | Google Colab, NVIDIA Tesla T4 |

## Results

### Reproduction of the paper's COCO result

| Metric | Paper (Su et al., 2023) | This implementation |
|---|---|---|
| mAP@0.5 | 0.501 | **0.503** (COCO API) / 0.502 |
| mAP@0.5:0.95 | 0.301 | **0.312** (COCO API) / 0.306 |

The reproduced mAP@0.5 matches the paper to within 0.002. The mAP@0.5:0.95 is slightly higher than reported (0.312 vs 0.301), possibly because the released code uses 5 time steps rather than the 4 reported in the paper.

### Road-user classes (COCO val2017)

| Class | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| person | 10,777 | 0.740 | 0.664 | **0.719** | 0.434 |
| bicycle | 314 | 0.705 | 0.427 | 0.494 | 0.238 |
| car | 1,918 | 0.650 | 0.507 | 0.539 | 0.299 |
| motorcycle | 367 | 0.739 | 0.569 | 0.664 | 0.341 |
| bus | 283 | 0.775 | 0.678 | 0.738 | 0.556 |
| truck | 414 | 0.684 | 0.333 | 0.416 | 0.243 |
| traffic light | 634 | 0.606 | 0.423 | 0.424 | 0.175 |

- Pedestrians (person) are detected well, with 0.719 mAP@0.5.
- Accuracy falls sharply for small objects (AP 0.138 small vs 0.443 large, COCO API), which matters for distant pedestrians.

### Street-scene demonstration

The detector was run on 20 COCO val2017 street scenes containing people, cars and traffic lights, showing only road-user classes. Average inference time was **126.5 ms per image** on a T4 GPU. Detections are listed in `results/street_scene_detections.txt`, and the output images are in `results/street_scenes/`.

## Files

| File | Description |
|---|---|
| `EMS_YOLO_Era5_Implementation.ipynb` | Complete Colab notebook (Runtime > Run all) |
| `apply_fixes.py` | Compatibility fixes for current PyTorch and NumPy |
| `eval_coco.py` | COCO val2017 evaluation script |
| `results/coco_val2017_evaluation.txt` | Full evaluation output |
| `results/street_scene_detections.txt` | Detections on the 20 street scenes |
| `results/street_scenes/` | Output images with bounding boxes |

## How to run

1. Open `EMS_YOLO_Era5_Implementation.ipynb` in Google Colab.
2. Select Runtime > Change runtime type > **T4 GPU**.
3. Select Runtime > **Run all** (about 20–30 minutes).

## Changes to the official code

The official code was written for PyTorch 1.10 and older NumPy. The following compatibility changes were made. None of them change the model, its weights or its detection logic.

1. Added a minimal replacement for the `visualizer` package, which is not available on pip and is only used to record attention maps.
2. Added `weights_only=False` to `torch.load` in `models/experimental.py` (required by PyTorch 2.6+).
3. Replaced `np.int` and `np.float` with `int` and `float` in `models/common.py`, `utils/datasets.py` and `utils/general.py` (removed in NumPy 1.24).
4. Changed `b, T, ch, h, w = im.shape` to `b, ch, h, w = im.shape[0], *im.shape[-3:]` in `models/common.py`, so single 4-D images are accepted.
5. Disabled the hard-coded `save_img=False` in `detect.py`, so output images are saved.
6. Replaced `np.trapz` with `np.trapezoid` in `utils/metrics.py` (removed in NumPy 2.0).

The repository's `val.py` is configured for the Gen1 dataset (2 classes, event input), so `eval_coco.py` was written to evaluate the COCO model using the repository's own data loader, model loader, NMS and metric functions.

## Limitations

- **No event-camera data:** COCO contains conventional images. The authors did not release a Gen1 model, and training one (Gen1 is about 200 GB) was not feasible on Colab. The paper reports Gen1 results of 0.267 mAP@0.5:0.95 for EMS-ResNet10 against 0.247 for the equivalent ANN.
- **No training:** the authors' trained model was evaluated; the model was not retrained.
- **Time steps:** the released code uses 5 time steps, while the paper reports 4 for COCO; the reproduced accuracy still matches.
- **Energy:** the paper's energy savings (5.83× on COCO) are theoretical estimates and were not measured, as no neuromorphic hardware was available.
