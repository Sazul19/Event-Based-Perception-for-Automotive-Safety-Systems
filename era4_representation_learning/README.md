# Era 4 reproduction: fixed vs. learned event representations (N-Cars)

This folder is a port of the code below (Gehrig et al., ICCV 2019) to Python 3.10+ / current
PyTorch, extended with `--representation {histogram,voxel,est}` to compare fixed event-to-frame
inputs (Era 3) with the learnable Event Spike Tensor (Era 4) using the same ResNet-34.
Every change from the original code is listed in [CHANGES.md](CHANGES.md).

| What | Where |
|---|---|
| Run everything (download, split, train, test, time, summarise) | `bash run_all.sh` (full) or `bash run_all.sh --sanity` (2 epochs) |
| Run on a Colab T4 | [colab_run.ipynb](colab_run.ipynb) |
| Dataset split sizes | `python prepare_ncars.py --raw_root ../data/N-Cars --out_root ../data/N-Cars-split` |
| Results | [results/README_results.md](results/README_results.md), `results/results.csv`, `results/*.png` |
| Fixed representations | [utils/representations.py](utils/representations.py) |
| Learnable EST (original) | `QuantizationLayer` in [utils/models.py](utils/models.py) |

Shared settings (in `run_all.sh`): seed 1, 30 epochs, batch size 4, Adam, lr 1e-4 halved every
10 epochs, 9 time bins, ImageNet-pretrained ResNet-34, checkpoint with the best validation accuracy.

---

*Original README follows. Its Python 3.7 / CUDA 10 instructions are outdated; see above.*

# Event Representation Learning

[![Event Representation Learning](resources/youtube_preview.png)](https://youtu.be/bQtSx59GXRY)

This repository contains learning code that implements 
event representation learning as described in Gehrig et al. ICCV'19. The paper can be found [here](http://rpg.ifi.uzh.ch/docs/ICCV19_Gehrig.pdf)

If you use this code in an academic context, please cite the following work:

[Daniel Gehrig](https://danielgehrig18.github.io/), [Antonio Loquercio](https://antonilo.github.io/), Konstantinos G. Derpanis, Davide Scaramuzza, "End-to-End Learning of Representations 
for Asynchronous Event-Based Data", The International Conference on Computer Vision (ICCV), 2019

```bibtex
@InProceedings{Gehrig_2019_ICCV,
  author = {Daniel Gehrig and Antonio Loquercio and Konstantinos G. Derpanis and Davide Scaramuzza},
  title = {End-to-End Learning of Representations for Asynchronous Event-Based Data},
  booktitle = {Int. Conf. Comput. Vis. (ICCV)},
  month = {October},
  year = {2019}
}
```

## Requirements

* Python 3.7
* virtualenv
* cuda 10

## Dependencies
Create a virtual environment with `python3.7` and activate it

    virtualenv venv -p /usr/local/bin/python3.7
    source venv/bin/activate

Install all dependencies by calling 

    pip install -r requirements.txt
   
## Training
Before training, download the `N-Caltech101` dataset and unzip it

    wget http://rpg.ifi.uzh.ch/datasets/gehrig_et_al_iccv19/N-Caltech101.zip 
    unzip N-Caltech101.zip
    
Then start training by calling

    python main.py --validation_dataset N-Caltech101/validation/ --training_dataset N-Caltech101/training/ --log_dir log/temp --device cuda:0

Here, `validation_dataset` and `training_dataset` should point to the folders where the training and validation set are stored.
`log_dir` controls logging and `device` controls on which device you want to train. Checkpoints and models with lowest validation loss will be saved in the root folder of `log_dir`.

The N-Cars dataset can be downloaded [here](http://rpg.ifi.uzh.ch/datasets/gehrig_et_al_iccv19/N-Cars.zip).

### Additional parameters 
* `--num_worker` how many threads to use to load data
* `--pin_memory` wether to pin memory or not
* `--num_epochs` number of epochs to train
* `--save_every_n_epochs` save a checkpoint every n epochs.
* `--batch_size` batch size for training

### Visualization

Training can be visualized by calling tensorboard

    tensorboard --logdir log/temp

Training and validation losses as well as classification accuracies are plotted. In addition, the learnt representations are visualized. The training and validation curves should look something like this:    
![alt_text](resources/tb.png)

## Testing
Once trained, the models can be tested by calling the following script:

    python testing.py --test N-Caltech101/testing/ --device cuda:0

Which will print the test score after iteration through the whole dataset.

    
