# Event-Based Perception for Automotive Safety Systems

Group 10, CM4604 Research Trends. Reproductions of open-source event-camera perception models, one
per research era, from hand-crafted descriptors to asynchronous graph networks with event-RGB
fusion.

## Eras

| Folder | Era | Model (paper) | Task / dataset | Reproduced result |
|---|---|---|---|---|
| [era2/](era2/) | 2 | HATS (Sironi et al., 2018) | Classification / N-Cars, N-MNIST | 87.52% (N-Cars), 98.23% (N-MNIST) |
| [era3/](era3/) | 3 | ASyNet sparse VGG13 (Messikommer et al., 2020) | Classification / N-Cars, 30% subset | 86.06% |
| [era4/](era4/) | 4 | EST + ResNet-34 (Gehrig et al., 2019), with histogram and voxel grid baselines | Classification / N-Cars | 94.13% (EST), 93.11% (histogram), 94.04% (voxel grid) |
| [era5/](era5/) | 5 | EMS-YOLO spiking detector (Su et al., 2023) | Object detection / COCO val2017 | 50.3% mAP@0.5, 31.2% mAP@0.5:0.95 |
| [era6/](era6/) | 6 | RVT-Base (Gehrig and Scaramuzza, 2023) | Object detection / Gen1 | 47.19% AP |
| [era7/](era7/) | 7 | DAGr-S (Gehrig and Scaramuzza, 2024) | Event-RGB detection / DSEC demo sequence | Qualitative, inference only |

Each folder has its own README with the environment, the changes made to the original code, and
the full results:
[era2](era2/README_Era2_HATS.md) ·
[era3](era3/README.md) ·
[era4](era4/README.md) ·
[era5](era5/README.md) ·
[era6](era6/README_era6.md) ·
[era7](era7/README_era7.md)

## Other material

- [Material/Appendix_A_reproductions.md](Material/Appendix_A_reproductions.md): Appendix A of the
  report, comparing the published and reproduced results across eras.
- `Material/`: project proposal (PDF).

Datasets are not stored in the repository (see [.gitignore](.gitignore)); each era's README
names the dataset and where it comes from.
