"""
[added] Latency benchmark for a trained checkpoint.

For every test sample (batch size 1, i.e. one 100 ms N-Cars sample at a time) we measure
two stages separately:

  1. representation time: events tensor (already on the GPU)  ->  grid representation
                          (model.quantization_layer: histogram / voxel grid / EST)
  2. network time:        grid representation  ->  class scores
                          (centre crop + resize to 224x224 + ResNet-34 forward)

Not timed: reading the .npy file, collating, and copying events from CPU to GPU, which
are the same for all representations.

GPU timing: CUDA kernels run asynchronously, so torch.cuda.synchronize() is called before
starting and after finishing each stage; otherwise the timer would only measure kernel
launch overhead. The first --warmup samples are processed but not timed (CUDA context
creation, cuDNN algorithm selection, memory allocator warm-up, lazy module init).

Usage:
    python benchmark.py --checkpoint runs/full/est/model_best.pth \
        --test_dataset ../data/N-Cars-split/testing --output runs/full/est/benchmark.json
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import torch
import tqdm

from utils.dataset import NCaltech101
from utils.loader import collate_events
from utils.models import Classifier


def FLAGS():
    parser = argparse.ArgumentParser("Measure representation and network latency per sample.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_dataset", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=50, help="untimed iterations first")
    parser.add_argument("--num_samples", type=int, default=0,
                        help="timed samples (0 = the whole test set)")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--output", required=True, help="JSON file for the results")
    return parser.parse_args()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def stats(times_s):
    ms = np.asarray(times_s) * 1000.0
    return {"mean": float(ms.mean()), "std": float(ms.std()), "median": float(np.median(ms)),
            "p95": float(np.percentile(ms, 95))}


if __name__ == "__main__":
    flags = FLAGS()
    device = torch.device(flags.device)
    torch.backends.cudnn.benchmark = False  # same setting as during training

    ckpt = torch.load(flags.checkpoint, map_location=device, weights_only=True)
    model = Classifier(**ckpt["model_kwargs"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device).eval()

    resolution = tuple(ckpt["model_kwargs"]["voxel_dimension"][1:])
    dataset = NCaltech101(flags.test_dataset, resolution=resolution)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                         num_workers=flags.num_workers, collate_fn=collate_events)

    num_timed = len(dataset) - flags.warmup if flags.num_samples <= 0 else flags.num_samples
    assert num_timed > 0 and flags.warmup + num_timed <= len(dataset), \
        f"not enough test samples ({len(dataset)}) for {flags.warmup} warm-up + {num_timed} timed"

    representation_times, network_times, num_events = [], [], []

    with torch.no_grad():
        for k, (events, labels) in enumerate(tqdm.tqdm(loader, total=flags.warmup + num_timed,
                                                       mininterval=10)):
            if k == flags.warmup + num_timed:
                break
            events = events.to(device)   # host -> device copy is not timed
            sync(device)

            # --- stage 1: representation
            t0 = time.perf_counter()
            representation = model.quantization_layer(events, batch_size=1)
            sync(device)
            t1 = time.perf_counter()

            # --- stage 2: network (identical code path for all representations)
            x = model.crop_and_resize_to_resolution(representation, model.crop_dimension)
            scores = model.classifier(x)
            sync(device)
            t2 = time.perf_counter()

            if k >= flags.warmup:
                representation_times.append(t1 - t0)
                network_times.append(t2 - t1)
                num_events.append(len(events))

    result = {
        "representation": ckpt["model_kwargs"]["representation"],
        "checkpoint": flags.checkpoint,
        "batch_size": 1,
        "warmup_iterations": flags.warmup,
        "timed_samples": len(representation_times),
        "mean_events_per_sample": float(np.mean(num_events)),
        "representation_time_ms": stats(representation_times),
        "network_time_ms": stats(network_times),
        "total_time_ms": stats(np.add(representation_times, network_times)),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trainable_parameters_representation": sum(
            p.numel() for p in model.quantization_layer.parameters() if p.requires_grad),
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                        else (platform.processor() or platform.machine()) + " (CPU)"),
        "timer": "time.perf_counter with torch.cuda.synchronize()" if device.type == "cuda"
                 else "time.perf_counter (CPU)",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    os.makedirs(os.path.dirname(os.path.abspath(flags.output)), exist_ok=True)
    with open(flags.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"[{result['representation']}] on {result['device_name']}, {result['timed_samples']} samples: "
          f"representation {result['representation_time_ms']['mean']:.3f} ms, "
          f"network {result['network_time_ms']['mean']:.3f} ms (mean per sample)")
