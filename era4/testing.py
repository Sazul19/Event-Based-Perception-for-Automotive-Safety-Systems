from os.path import dirname
import argparse
import json
import torch
import tqdm
import os

# [port] upstream imported `from loader import Loader` etc., which fails when the script is
# run from the repository root; the modules live in the utils/ package.
from utils.loader import Loader
from utils.loss import cross_entropy_loss_and_accuracy
from utils.models import Classifier
from utils.dataset import NCaltech101


def str2bool(v):
    return str(v).lower() in ("1", "true", "yes", "y")


def FLAGS():
    parser = argparse.ArgumentParser(
        """Deep Learning for Events. Supply a config file.""")

    # can be set in config
    parser.add_argument("--checkpoint", default="", required=True)
    parser.add_argument("--test_dataset", default="", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pin_memory", type=str2bool, default=True)
    # [added] where to write the result as JSON
    parser.add_argument("--output", default="", help="optional path of a JSON file with the results")

    flags = parser.parse_args()

    assert os.path.isfile(flags.checkpoint), f"Checkpoint {flags.checkpoint} not found."
    assert os.path.isdir(flags.test_dataset), f"Test dataset directory {flags.test_dataset} not found."

    print(f"----------------------------\n"
          f"Starting testing with \n"
          f"checkpoint: {flags.checkpoint}\n"
          f"test_dataset: {flags.test_dataset}\n"
          f"batch_size: {flags.batch_size}\n"
          f"device: {flags.device}\n"
          f"----------------------------")

    return flags


if __name__ == '__main__':
    flags = FLAGS()

    # model, load and put to device
    # [port] the network is rebuilt from the settings stored in the checkpoint by main.py
    # (representation, number of classes, resolution); pretrained=False because all weights
    # are overwritten by the checkpoint anyway.
    ckpt = torch.load(flags.checkpoint, map_location=flags.device, weights_only=True)
    model = Classifier(**ckpt["model_kwargs"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(flags.device)

    resolution = tuple(ckpt["model_kwargs"]["voxel_dimension"][1:])
    test_dataset = NCaltech101(flags.test_dataset, resolution=resolution)
    assert test_dataset.classes == ckpt["classes"], "test class folders differ from training"

    # construct loader, responsible for streaming data to gpu
    test_loader = Loader(test_dataset, flags, flags.device, shuffle=False)

    model = model.eval()
    sum_correct = 0
    sum_loss = 0.0

    print("Test step")
    for events, labels in tqdm.tqdm(test_loader, mininterval=10):
        with torch.no_grad():
            pred_labels, _ = model(events, batch_size=len(labels))
            loss, accuracy = cross_entropy_loss_and_accuracy(pred_labels, labels)

        # [port] count correct predictions instead of averaging per-batch accuracies, so the
        # result is the exact fraction of correctly classified test samples
        sum_correct += int((pred_labels.argmax(1) == labels).sum().item())
        sum_loss += loss.item() * len(labels)

    num_samples = len(test_dataset)
    test_loss = sum_loss / num_samples
    test_accuracy = sum_correct / num_samples

    print(f"Test Loss: {test_loss}, Test Accuracy: {test_accuracy} ({sum_correct}/{num_samples})")

    if flags.output:
        with open(flags.output, "w") as f:
            json.dump({
                "representation": ckpt["model_kwargs"]["representation"],
                "checkpoint": flags.checkpoint,
                "checkpoint_epoch": ckpt["epoch"],
                "checkpoint_val_accuracy": ckpt["val_accuracy"],
                "test_samples": num_samples,
                "test_correct": sum_correct,
                "test_accuracy": test_accuracy,
                "test_loss": test_loss,
            }, f, indent=2)
