import argparse
from os.path import dirname, join, isfile
import torch
import torchvision
import os
import sys
import json
import time
import random
import platform
import numpy as np
import tqdm

from utils.models import Classifier, REPRESENTATIONS
from torch.utils.tensorboard import SummaryWriter
from utils.loader import Loader
from utils.loss import cross_entropy_loss_and_accuracy
from utils.dataset import NCaltech101


# [port] upstream seeded torch/numpy here at import time with a hard-coded 1;
# seeding now happens in seed_everything(flags.seed) below.


def str2bool(v):
    # [port] argparse's type=bool turns any non-empty string (also "False") into True
    return str(v).lower() in ("1", "true", "yes", "y")


def FLAGS():
    parser = argparse.ArgumentParser("""Train classifier using a learnt quantization layer.""")

    # training / validation dataset
    parser.add_argument("--validation_dataset", default="", required=True)
    parser.add_argument("--training_dataset", default="", required=True)

    # logging options
    parser.add_argument("--log_dir", default="", required=True)

    # loader and device options
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pin_memory", type=str2bool, default=True)
    parser.add_argument("--batch_size", type=int, default=4)

    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--save_every_n_epochs", type=int, default=5,
                        help="extra checkpoint every n epochs (0 = off)")

    # [added] options for the representation comparison. Defaults reproduce upstream behaviour.
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="est",
                        help="histogram: fixed per-polarity counts | voxel: fixed voxel grid "
                             "(Zhu et al. 2019) | est: learnable Event Spike Tensor (upstream)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_decay", type=float, default=0.5)
    parser.add_argument("--lr_decay_every_n_epochs", type=int, default=10)
    parser.add_argument("--num_bins", type=int, default=9, help="time bins C (voxel and est)")
    parser.add_argument("--sensor_height", type=int, default=180, help="N-Caltech101: 180, N-Cars: 100")
    parser.add_argument("--sensor_width", type=int, default=240, help="N-Caltech101: 240, N-Cars: 120")
    parser.add_argument("--resume", type=str2bool, default=False,
                        help="continue from <log_dir>/last.pth if it exists")

    flags = parser.parse_args()

    # [port] log_dir is created if needed (upstream asserted that its parent exists)
    os.makedirs(flags.log_dir, exist_ok=True)
    assert os.path.isdir(flags.validation_dataset), f"Validation dataset directory {flags.validation_dataset} not found."
    assert os.path.isdir(flags.training_dataset), f"Training dataset directory {flags.training_dataset} not found."

    print(f"----------------------------\n"
          f"Starting training with \n"
          f"representation: {flags.representation}\n"
          f"num_epochs: {flags.num_epochs}\n"
          f"batch_size: {flags.batch_size}\n"
          f"lr: {flags.lr}\n"
          f"seed: {flags.seed}\n"
          f"device: {flags.device}\n"
          f"log_dir: {flags.log_dir}\n"
          f"training_dataset: {flags.training_dataset}\n"
          f"validation_dataset: {flags.validation_dataset}\n"
          f"----------------------------")

    return flags


def seed_everything(seed):
    """[added] Seed every random number generator we use, and ask cuDNN for deterministic
    kernels. Note: some CUDA ops (e.g. the atomic adds in Tensor.put_(accumulate=True)) are
    still not bit-exact between runs, so GPU results can differ in the last digits."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def environment_info(device):
    """[added] Software / hardware versions, stored with every run."""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(torch.device(device))
                        if str(device).startswith("cuda") else platform.processor() or platform.machine()),
    }
    return info


def count_trainable_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def sync(device):
    # wait for queued GPU work before reading a wall-clock timer
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))


def percentile(t, q):
    B, C, H, W = t.shape
    k = 1 + round(.01 * float(q) * (C * H * W - 1))
    result = t.view(B, -1).kthvalue(k).values
    return result[:,None,None,None]

def create_image(representation):
    B, C, H, W = representation.shape
    # [added] the upstream code assumes C is a multiple of 3 (true for the 18-channel EST).
    # The 2-channel histogram is padded with an empty third channel to display it as RGB.
    if C % 3 != 0:
        pad = representation.new_zeros(B, 3 - C % 3, H, W)
        representation = torch.cat([representation, pad], 1)
        C = representation.shape[1]
    representation = representation.view(B, 3, C // 3, H, W).sum(2)

    # do robust min max norm
    representation = representation.detach().cpu()
    robust_max_vals = percentile(representation, 99)
    robust_min_vals = percentile(representation, 1)

    # [added] small epsilon: avoids 0/0 for (near-)empty images
    representation = (representation - robust_min_vals)/(robust_max_vals - robust_min_vals + 1e-8)
    representation = torch.clamp(255*representation, 0, 255).byte()

    representation = torchvision.utils.make_grid(representation)

    return representation


def run_epoch(model, loader, optimizer=None):
    """[added] One pass over `loader`; trains if an optimizer is given, otherwise evaluates.
    Returns sample-weighted mean loss and accuracy (upstream averaged per-batch values, which
    over-weights a smaller last batch), plus the last representation for visualisation."""
    training = optimizer is not None
    model.train(training)
    sum_loss, sum_correct, num_samples = 0.0, 0.0, 0
    representation = None

    for events, labels in tqdm.tqdm(loader, mininterval=10):
        with torch.set_grad_enabled(training):
            if training:
                optimizer.zero_grad()
            pred_labels, representation = model(events, batch_size=len(labels))
            loss, accuracy = cross_entropy_loss_and_accuracy(pred_labels, labels)
            if training:
                loss.backward()
                optimizer.step()

        n = len(labels)
        # [port] .item(): upstream accumulated the loss tensors themselves, which keeps
        # autograd history alive across the whole epoch
        sum_loss += loss.item() * n
        sum_correct += accuracy.item() * n
        num_samples += n

    return sum_loss / num_samples, sum_correct / num_samples, representation


if __name__ == '__main__':
    flags = FLAGS()
    seed_everything(flags.seed)
    device = torch.device(flags.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but not available"

    resolution = (flags.sensor_height, flags.sensor_width)

    # datasets, add augmentation to training set
    training_dataset = NCaltech101(flags.training_dataset, augmentation=True, resolution=resolution)
    validation_dataset = NCaltech101(flags.validation_dataset, resolution=resolution)
    # [added] number of classes from the data (upstream hard-coded 101 for N-Caltech101)
    assert training_dataset.classes == validation_dataset.classes, "class folders differ"
    num_classes = len(training_dataset.classes)

    # construct loader, handles data streaming to gpu
    # [added] training: seeded shuffling; validation: fixed order
    training_loader = Loader(training_dataset, flags, device=flags.device, shuffle=True, seed=flags.seed)
    validation_loader = Loader(validation_dataset, flags, device=flags.device, shuffle=False)

    # model, and put to device
    # [added] model_kwargs are stored in every checkpoint so testing.py / benchmark.py can
    # rebuild exactly the same network.
    model_kwargs = dict(voxel_dimension=(flags.num_bins, *resolution),
                        num_classes=num_classes,
                        representation=flags.representation)
    model = Classifier(**model_kwargs)
    model = model.to(flags.device)

    # optimizer and lr scheduler
    optimizer = torch.optim.Adam(model.parameters(), lr=flags.lr)
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, flags.lr_decay)

    writer = SummaryWriter(flags.log_dir)

    # [added] everything needed to describe / reproduce the run
    num_params = count_trainable_parameters(model)
    num_params_representation = count_trainable_parameters(model.quantization_layer)
    config = {
        "flags": vars(flags),
        "model_kwargs": model_kwargs,
        "classes": training_dataset.classes,
        "num_training_samples": len(training_dataset),
        "num_validation_samples": len(validation_dataset),
        "trainable_parameters": num_params,
        "trainable_parameters_representation": num_params_representation,
        "optimizer": "Adam",
        "lr_schedule": f"ExponentialLR(gamma={flags.lr_decay}) stepped every "
                       f"{flags.lr_decay_every_n_epochs} epochs",
        "model_selection": "checkpoint with the highest validation accuracy",
        "command": " ".join(sys.argv),
        "environment": environment_info(device),
    }
    print(f"Trainable parameters: {num_params:,} (representation: {num_params_representation:,})")

    iteration = 0
    start_epoch = 0
    best_validation_accuracy = -1.0
    best_epoch = -1
    history = []          # one dict per epoch, also written to history.csv
    resumed_from_epochs = []

    # [added] resume after an interruption (e.g. a Colab disconnect)
    last_path = join(flags.log_dir, "last.pth")
    if flags.resume and isfile(last_path):
        # map to CPU: RNG states must be CPU tensors; load_state_dict moves weights to the device
        ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        lr_scheduler.load_state_dict(ckpt["lr_scheduler"])
        torch.set_rng_state(ckpt["rng_torch"])
        if device.type == "cuda" and ckpt["rng_cuda"] is not None:
            torch.cuda.set_rng_state(ckpt["rng_cuda"], device)
        np_state = ckpt["rng_numpy"]
        np.random.set_state((np_state[0], np.array(np_state[1], dtype=np.uint32), *np_state[2:]))
        training_loader.generator.set_state(ckpt["rng_loader"])
        start_epoch, iteration = ckpt["epoch"], ckpt["iteration"]
        best_validation_accuracy, best_epoch = ckpt["best_validation_accuracy"], ckpt["best_epoch"]
        history = ckpt["history"]
        resumed_from_epochs = ckpt["resumed_from_epochs"] + [start_epoch]
        print(f"Resumed from {last_path} after epoch {start_epoch}")
    else:
        with open(join(flags.log_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    # [port] upstream validated *before* training in every epoch, so the last epoch of
    # training was never validated. Here each epoch trains first, then validates.
    for i in range(start_epoch, flags.num_epochs):
        sync(device)
        epoch_start = time.perf_counter()

        print(f"Training step [{i:3d}/{flags.num_epochs:3d}]")
        lr = optimizer.param_groups[0]["lr"]
        training_loss, training_accuracy, representation = run_epoch(model, training_loader, optimizer)
        iteration += len(training_loader)

        # same schedule as upstream (`if i % 10 == 9`): halve the lr every 10 epochs
        if i % flags.lr_decay_every_n_epochs == flags.lr_decay_every_n_epochs - 1:
            lr_scheduler.step()

        sync(device)
        training_phase_time = time.perf_counter() - epoch_start
        print(f"Training Iteration {iteration:5d}  Loss {training_loss:.4f}  Accuracy {training_accuracy:.4f}")

        writer.add_scalar("training/accuracy", training_accuracy, iteration)
        writer.add_scalar("training/loss", training_loss, iteration)
        writer.add_image("training/representation", create_image(representation), iteration)

        print(f"Validation step [{i:3d}/{flags.num_epochs:3d}]")
        validation_loss, validation_accuracy, representation = run_epoch(model, validation_loader)

        sync(device)
        epoch_time = time.perf_counter() - epoch_start

        writer.add_scalar("validation/accuracy", validation_accuracy, iteration)
        writer.add_scalar("validation/loss", validation_loss, iteration)
        writer.add_image("validation/representation", create_image(representation), iteration)
        print(f"Validation Loss {validation_loss:.4f}  Accuracy {validation_accuracy:.4f}  "
              f"(epoch time {epoch_time:.1f} s)")

        history.append({
            "epoch": i + 1, "iteration": iteration, "lr": lr,
            "train_loss": training_loss, "train_accuracy": training_accuracy,
            "val_loss": validation_loss, "val_accuracy": validation_accuracy,
            "train_phase_time_s": training_phase_time, "epoch_time_s": epoch_time,
            # recorded per epoch: after a resume, Colab may assign a different GPU
            "device_name": config["environment"]["device_name"].replace(",", " "),
        })

        # [port] model selection by highest validation *accuracy* (upstream: lowest loss),
        # saved inside log_dir (upstream: hard-coded "log/")
        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = i + 1
            torch.save({
                "state_dict": model.state_dict(),
                "model_kwargs": model_kwargs,
                "classes": training_dataset.classes,
                "epoch": best_epoch,
                "iteration": iteration,
                "val_accuracy": validation_accuracy,
                "val_loss": validation_loss,
            }, join(flags.log_dir, "model_best.pth"))
            print("New best validation accuracy", validation_accuracy)

        if flags.save_every_n_epochs > 0 and (i + 1) % flags.save_every_n_epochs == 0:
            torch.save({"state_dict": model.state_dict(), "model_kwargs": model_kwargs,
                        "epoch": i + 1, "iteration": iteration},
                       join(flags.log_dir, "checkpoint_epoch%03d.pth" % (i + 1)))

        # [added] full training state for --resume, overwritten every epoch
        np_state = np.random.get_state()
        torch.save({
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "rng_numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
            "rng_loader": training_loader.generator.get_state(),
            "epoch": i + 1, "iteration": iteration,
            "best_validation_accuracy": best_validation_accuracy, "best_epoch": best_epoch,
            "history": history, "resumed_from_epochs": resumed_from_epochs,
        }, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)  # atomic: never leaves a half-written file

        # [added] per-epoch log and a summary that is valid even if the run is cut short
        with open(join(flags.log_dir, "history.csv"), "w") as f:
            f.write(",".join(history[0].keys()) + "\n")
            for row in history:
                f.write(",".join(str(v) for v in row.values()) + "\n")

        with open(join(flags.log_dir, "train_summary.json"), "w") as f:
            json.dump({
                "representation": flags.representation,
                "status": "completed" if i + 1 == flags.num_epochs else "running",
                "epochs_completed": i + 1,
                "epochs_planned": flags.num_epochs,
                "best_epoch": best_epoch,
                "best_val_accuracy": best_validation_accuracy,
                # wall-clock training time = sum over epochs of (training pass + validation pass)
                "training_time_s": sum(h["epoch_time_s"] for h in history),
                "training_phase_time_s": sum(h["train_phase_time_s"] for h in history),
                "resumed_after_epochs": resumed_from_epochs,
                "trainable_parameters": num_params,
                "trainable_parameters_representation": num_params_representation,
                "device_names": sorted({h["device_name"] for h in history}),
            }, f, indent=2)

    writer.close()
