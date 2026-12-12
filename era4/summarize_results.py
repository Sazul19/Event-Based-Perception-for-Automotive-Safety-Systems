"""
[added] Collect the outputs of the three runs into

    <results_dir>/results.csv
    <results_dir>/accuracy_vs_latency.png
    <results_dir>/training_curves.png
    <results_dir>/README_results.md
    <results_dir>/configs/<representation>.json   (copy of each run's config.json)

Only numbers found in the run folders are reported. A run that is missing a file is
listed with its status (e.g. "training incomplete", "test missing") and empty cells;
nothing is filled in or estimated.

Expected layout of each run folder <runs_dir>/<representation>/ (written by run_all.sh):
    config.json, train_summary.json, history.csv   <- main.py
    test.json                                      <- testing.py
    benchmark.json                                 <- benchmark.py
"""
import argparse
import csv
import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPRESENTATIONS = ["histogram", "voxel", "est"]
LABELS = {"histogram": "Histogram (fixed)", "voxel": "Voxel grid (fixed)", "est": "EST (learned)"}
# fixed colour per representation (first three slots of a colour-blind-validated palette)
COLORS = {"histogram": "#257de0", "voxel": "#f47230", "est": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# Published reference numbers (NOT measured here). Read from the papers, see README text.
LITERATURE = [
    ("HATS (linear SVM)", "0.902",
     "Sironi et al., CVPR 2018; figure as given in the project brief, and also listed as "
     "HATS [59] in Gehrig et al. 2019, Table 3"),
    ("EST, time-stamp measurement, learned kernel, ResNet-34", "0.925",
     "Gehrig et al., ICCV 2019, Table 3 (p. 6), and Table 2 'learnt' row"),
    ("Two-Channel Image (event count), ResNet-34", "0.861", "Gehrig et al., ICCV 2019, Table 3"),
    ("Voxel Grid (polarity), ResNet-34", "0.865", "Gehrig et al., ICCV 2019, Table 3"),
]


def FLAGS():
    p = argparse.ArgumentParser("Summarise the three runs")
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--results_dir", required=True)
    p.add_argument("--title", default="Era 4 reproduction: fixed vs. learned event representations on N-Cars")
    p.add_argument("--note", default="", help="extra note shown at the top of README_results.md")
    return p.parse_args()


def load_json(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return None


def load_history(path):
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k != "device_name":
                r[k] = float(r[k])
    return rows


def collect(runs_dir):
    runs = {}
    for rep in REPRESENTATIONS:
        d = os.path.join(runs_dir, rep)
        run = {
            "config": load_json(os.path.join(d, "config.json")),
            "train": load_json(os.path.join(d, "train_summary.json")),
            "test": load_json(os.path.join(d, "test.json")),
            "bench": load_json(os.path.join(d, "benchmark.json")),
            "history": load_history(os.path.join(d, "history.csv")),
        }
        problems = []
        if run["train"] is None:
            problems.append("not trained")
        elif run["train"]["status"] != "completed":
            problems.append(f"training incomplete ({run['train']['epochs_completed']}/"
                            f"{run['train']['epochs_planned']} epochs)")
        if run["test"] is None:
            problems.append("test missing")
        if run["bench"] is None:
            problems.append("benchmark missing")
        run["status"] = "; ".join(problems) if problems else "completed"
        runs[rep] = run
    return runs


def csv_rows(runs):
    rows = []
    for rep, r in runs.items():
        cfg, tr, te, be = r["config"], r["train"], r["test"], r["bench"]
        flags = cfg["flags"] if cfg else {}
        rows.append({
            "representation": rep,
            "status": r["status"],
            "input_channels": {"histogram": 2, "voxel": flags.get("num_bins", ""),
                               "est": 2 * flags["num_bins"] if flags else ""}[rep],
            "test_accuracy": te["test_accuracy"] if te else "",
            "test_correct": te["test_correct"] if te else "",
            "test_samples": te["test_samples"] if te else "",
            "best_epoch": tr["best_epoch"] if tr else "",
            "best_val_accuracy": tr["best_val_accuracy"] if tr else "",
            "epochs_completed": tr["epochs_completed"] if tr else "",
            "epochs_planned": tr["epochs_planned"] if tr else flags.get("num_epochs", ""),
            "representation_time_ms_mean": be["representation_time_ms"]["mean"] if be else "",
            "representation_time_ms_std": be["representation_time_ms"]["std"] if be else "",
            "network_time_ms_mean": be["network_time_ms"]["mean"] if be else "",
            "network_time_ms_std": be["network_time_ms"]["std"] if be else "",
            "total_time_ms_mean": be["total_time_ms"]["mean"] if be else "",
            "timing_samples": be["timed_samples"] if be else "",
            "timing_warmup_iterations": be["warmup_iterations"] if be else "",
            "timing_device": be["device_name"] if be else "",
            "trainable_parameters": tr["trainable_parameters"] if tr else "",
            "trainable_parameters_representation": tr["trainable_parameters_representation"] if tr else "",
            "training_time_s": tr["training_time_s"] if tr else "",
            "training_phase_time_s": tr["training_phase_time_s"] if tr else "",
            "training_device": ";".join(tr["device_names"]) if tr else "",
            "resumed_after_epochs": " ".join(map(str, tr["resumed_after_epochs"])) if tr else "",
            "seed": flags.get("seed", ""),
            "batch_size": flags.get("batch_size", ""),
            "lr": flags.get("lr", ""),
            "torch": cfg["environment"]["torch"] if cfg else "",
            "cuda": cfg["environment"]["cuda"] if cfg else "",
        })
    return rows


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_accuracy_vs_latency(rows, path, subtitle):
    pts = [r for r in rows if r["test_accuracy"] != "" and r["total_time_ms_mean"] != ""]
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    style_axes(ax)
    if not pts:
        ax.text(0.5, 0.5, "no completed runs yet", ha="center", va="center", color=TEXT_2,
                transform=ax.transAxes)
    for r in pts:
        rep = r["representation"]
        x, y = r["total_time_ms_mean"], 100 * r["test_accuracy"]
        ax.scatter([x], [y], s=90, color=COLORS[rep], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{LABELS[rep]}\n{y:.2f}% | {r['representation_time_ms_mean']:.2f} + "
                    f"{r['network_time_ms_mean']:.2f} ms",
                    (x, y), xytext=(8, 6), textcoords="offset points", fontsize=8.5, color=TEXT)
    if pts:
        xs = [r["total_time_ms_mean"] for r in pts]
        ys = [100 * r["test_accuracy"] for r in pts]
        xpad = max(0.15 * (max(xs) - min(xs)), 0.3)
        ypad = max(0.25 * (max(ys) - min(ys)), 0.5)
        ax.set_xlim(min(xs) - xpad, max(xs) + 3.5 * xpad)
        ax.set_ylim(min(ys) - ypad, max(ys) + 1.5 * ypad)
    ax.set_xlabel("Mean latency per sample (ms) = representation + network, batch size 1",
                  color=TEXT, fontsize=9)
    ax.set_ylabel("Test accuracy (%)", color=TEXT, fontsize=9)
    ax.set_title("N-Cars: test accuracy vs. latency per sample", color=TEXT, fontsize=11, loc="left",
                 pad=16)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8, color=TEXT_2, va="bottom")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(runs, path, subtitle):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for ax, metric, ylabel in [(axes[0], "loss", "Cross-entropy loss"),
                               (axes[1], "accuracy", "Accuracy (%)")]:
        style_axes(ax)
        scale = 100 if metric == "accuracy" else 1
        for rep in REPRESENTATIONS:
            h = runs[rep]["history"]
            if not h:
                continue
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [scale * r[f"train_{metric}"] for r in h], color=COLORS[rep], linewidth=2,
                    marker="o", markersize=4, label=f"{LABELS[rep]} - train")
            ax.plot(ep, [scale * r[f"val_{metric}"] for r in h], color=COLORS[rep], linewidth=2,
                    linestyle="--", marker="s", markersize=4, label=f"{LABELS[rep]} - validation")
        ax.set_xlabel("Epoch", color=TEXT, fontsize=9)
        ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
        ax.xaxis.get_major_locator().set_params(integer=True)
    axes[0].set_title("Training curves (solid: training, dashed: validation)", color=TEXT,
                      fontsize=11, loc="left", pad=16)
    axes[0].text(0, 1.015, subtitle, transform=axes[0].transAxes, fontsize=8, color=TEXT_2, va="bottom")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fmt(v, spec):
    return "n/a" if v == "" else format(v, spec)


def readme(rows, runs, flags, split_report):
    done = [r for r in rows if r["status"] == "completed"]
    any_cfg = next((r["config"] for r in runs.values() if r["config"]), None)
    f = any_cfg["flags"] if any_cfg else {}
    devices = sorted({r["timing_device"] for r in rows if r["timing_device"]})

    out = [f"# {flags.title}", ""]
    if flags.note:
        out += [f"> **{flags.note}**", ""]
    out += ["All numbers in the first two tables were produced by the code in this folder "
            "(`run_all.sh`) and are read from the run outputs by `summarize_results.py`. "
            "Published numbers are kept separately at the end.", ""]

    # --- status
    out += ["## Run status", "", "| Representation | Status | Epochs completed | Resumed after epoch(s) |",
            "|---|---|---|---|"]
    for r in rows:
        out.append(f"| {LABELS[r['representation']]} | {r['status']} | "
                   f"{r['epochs_completed'] or 'n/a'} / {r['epochs_planned'] or 'n/a'} | "
                   f"{r['resumed_after_epochs'] or '-'} |")
    out.append("")

    # --- measured results
    out += ["## Measured results (this reproduction)", "",
            f"Device used for timing: {', '.join(devices) if devices else 'n/a'}. "
            f"Timing: batch size 1, mean ± standard deviation over the timed test samples "
            f"({', '.join(sorted({str(r['timing_samples']) for r in rows if r['timing_samples'] != ''})) or 'n/a'}), "
            f"after {', '.join(sorted({str(r['timing_warmup_iterations']) for r in rows if r['timing_warmup_iterations'] != ''})) or 'n/a'} "
            f"warm-up iterations; timer: {', '.join(sorted({r['bench']['timer'] for r in runs.values() if r['bench']})) or 'n/a'}. "
            f"Data loading and the CPU-to-GPU copy of the events are not included.", "",
            "| Representation | Input channels | Test accuracy | Best val. accuracy (epoch) | "
            "Representation time (ms) | Network time (ms) | Total (ms) | Trainable parameters "
            "(of which representation) | Training time (min) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        acc = "n/a" if r["test_accuracy"] == "" else \
            f"{100 * r['test_accuracy']:.2f}% ({r['test_correct']}/{r['test_samples']})"
        val = "n/a" if r["best_val_accuracy"] == "" else \
            f"{100 * r['best_val_accuracy']:.2f}% ({r['best_epoch']})"
        rep_t = "n/a" if r["representation_time_ms_mean"] == "" else \
            f"{r['representation_time_ms_mean']:.3f} ± {r['representation_time_ms_std']:.3f}"
        net_t = "n/a" if r["network_time_ms_mean"] == "" else \
            f"{r['network_time_ms_mean']:.3f} ± {r['network_time_ms_std']:.3f}"
        params = "n/a" if r["trainable_parameters"] == "" else \
            f"{r['trainable_parameters']:,} ({r['trainable_parameters_representation']:,})"
        minutes = "n/a" if r["training_time_s"] == "" else f"{r['training_time_s'] / 60:.1f}"
        out.append(f"| {LABELS[r['representation']]} | {r['input_channels']} | {acc} | {val} | "
                   f"{rep_t} | {net_t} | {fmt(r['total_time_ms_mean'], '.3f')} | {params} | {minutes} |")
    out += ["", "Training time = wall-clock time of all epochs (training pass + validation pass), "
            "excluding testing and benchmarking. Raw values: `results.csv`.", "",
            "![accuracy vs latency](accuracy_vs_latency.png)", "",
            "![training curves](training_curves.png)", ""]

    # --- factual comparison, derived only from the numbers above
    out += ["## Comparison (derived from the measured numbers above)", ""]
    if len(done) < 2:
        out += ["Fewer than two runs completed, so no comparison is made.", ""]
    else:
        by_acc = sorted(done, key=lambda r: r["test_accuracy"], reverse=True)
        out.append("- Test accuracy, highest to lowest: " + ", ".join(
            f"{LABELS[r['representation']]} {100 * r['test_accuracy']:.2f}%" for r in by_acc) + ".")
        best, worst = by_acc[0], by_acc[-1]
        out.append(f"- The spread between the highest and lowest test accuracy is "
                   f"{100 * (best['test_accuracy'] - worst['test_accuracy']):.2f} percentage points "
                   f"on {best['test_samples']} test samples.")
        by_lat = sorted(done, key=lambda r: r["total_time_ms_mean"])
        out.append("- Total latency per sample, lowest to highest: " + ", ".join(
            f"{LABELS[r['representation']]} {r['total_time_ms_mean']:.3f} ms" for r in by_lat) + ".")
        out.append("- Representation time as a share of total latency: " + ", ".join(
            f"{LABELS[r['representation']]} "
            f"{100 * r['representation_time_ms_mean'] / r['total_time_ms_mean']:.1f}%" for r in done) + ".")
        out.append("- Trainable parameters differ only in the first convolution (2, 9 or 18 input "
                   "channels) and, for EST, the 1-30-30-1 kernel MLP: " + ", ".join(
                       f"{LABELS[r['representation']]} {r['trainable_parameters']:,}" for r in done) + ".")
        out.append("- Training time: " + ", ".join(
            f"{LABELS[r['representation']]} {r['training_time_s'] / 60:.1f} min" for r in done) + ".")
        out.append("- Each configuration was trained once (seed "
                   f"{f.get('seed', 'n/a')}); differences between runs of the same configuration "
                   "with other seeds were not measured.")
        out.append("")

    # --- setup
    out += ["## Experimental setup", "",
            f"- Data: preprocessed N-Cars of Gehrig et al. (`N-Cars.zip`). It ships only `train/` and "
            f"`test/`; a fixed, class-stratified 10% of `train/` is held out for validation "
            f"(`splits/ncars_validation_files.txt`). The test split is used only once per model, "
            f"after model selection.",
            f"- Classifier: ImageNet-pretrained ResNet-34; first convolution and final layer "
            f"replaced (randomly initialised) for every representation, as in the original code.",
            f"- Training (identical for all three): seed {f.get('seed', 'n/a')}, "
            f"{f.get('num_epochs', 'n/a')} epochs, batch size {f.get('batch_size', 'n/a')}, Adam, "
            f"learning rate {f.get('lr', 'n/a')} halved every {f.get('lr_decay_every_n_epochs', 'n/a')} "
            f"epochs, random shift (±20 px) and horizontal flip augmentation, same order of "
            f"training batches and augmentations for every representation.",
            "- Model selection: the epoch with the highest validation accuracy.",
            "- Per-run configuration: `configs/<representation>.json`.", ""]
    if split_report:
        out += ["Split sizes:", "", "```", split_report.rstrip(), "```", ""]

    # --- literature
    out += ["## From the literature (not measured in this project)", "",
            "These numbers are copied from publications and were **not** produced by this code. "
            "They used different training settings (Gehrig et al. report Adam with learning rate "
            "1e-5, batch size 100 on N-Cars, and learning rate halved every 10,000 iterations, "
            "versus the public code's defaults used here) and possibly a different validation "
            "protocol, so they are not directly comparable to the table above.", "",
            "| Method | N-Cars test accuracy | Source |", "|---|---|---|"]
    out += [f"| {m} | {a} | {s} |" for m, a, s in LITERATURE]
    out += ["", "For timing, Gehrig et al. (Table 6) report 0.38 ms for EST generation (on a CPU, "
            "Intel i7 2.7 GHz) and 6.47 ms for ResNet-34 inference (GeForce RTX 2080 Ti); other "
            "hardware than ours.", ""]
    return "\n".join(out)


if __name__ == "__main__":
    flags = FLAGS()
    os.makedirs(flags.results_dir, exist_ok=True)
    runs = collect(flags.runs_dir)
    rows = csv_rows(runs)

    with open(os.path.join(flags.results_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    os.makedirs(os.path.join(flags.results_dir, "configs"), exist_ok=True)
    for rep in REPRESENTATIONS:
        src = os.path.join(flags.runs_dir, rep, "config.json")
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(flags.results_dir, "configs", f"{rep}.json"))

    devices = sorted({r["timing_device"] for r in rows if r["timing_device"]})
    any_cfg = next((r["config"] for r in runs.values() if r["config"]), None)
    subtitle = (f"{any_cfg['flags']['num_epochs']} epochs, seed {any_cfg['flags']['seed']}, "
                if any_cfg else "") + (", ".join(devices) if devices else "")
    plot_accuracy_vs_latency(rows, os.path.join(flags.results_dir, "accuracy_vs_latency.png"), subtitle)
    plot_training_curves(runs, os.path.join(flags.results_dir, "training_curves.png"), subtitle)

    split_path = os.path.join(flags.results_dir, "dataset_splits.txt")
    split_report = open(split_path).read() if os.path.isfile(split_path) else ""
    with open(os.path.join(flags.results_dir, "README_results.md"), "w") as f:
        f.write(readme(rows, runs, flags, split_report))

    for r in rows:
        print(f"{r['representation']:10s} status={r['status']:<12s} test_acc={r['test_accuracy']} "
              f"rep_ms={r['representation_time_ms_mean']} net_ms={r['network_time_ms_mean']} "
              f"params={r['trainable_parameters']} train_s={r['training_time_s']}")
    print(f"Wrote {flags.results_dir}/results.csv, accuracy_vs_latency.png, training_curves.png, README_results.md")
