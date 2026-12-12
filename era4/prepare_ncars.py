"""
[added] Prepare the preprocessed N-Cars dataset for training and print the split sizes.

The preprocessed N-Cars.zip of Gehrig et al. contains only two splits:

    N-Cars/train/{background,cars}/*.npy
    N-Cars/test/{background,cars}/*.npy

There is no validation split, but we need one to choose the best checkpoint without
looking at the test set. We therefore hold out a fixed, class-stratified fraction of
`train` as validation. The list of held-out files is stored in
splits/ncars_validation_files.txt (part of the repository), so every run, on every machine,
uses exactly the same split.

The script creates a folder layout of symbolic links that main.py / testing.py can read
directly (the original files are not moved or copied):

    <out_root>/training/<class>/*.npy    = train minus validation files
    <out_root>/validation/<class>/*.npy  = held-out validation files
    <out_root>/testing/<class>/*.npy     = the official test split, unchanged
"""
import argparse
import os
import shutil

import numpy as np

MARKER = ".created_by_prepare_ncars"


def FLAGS():
    parser = argparse.ArgumentParser("Create the N-Cars train/validation/test folders")
    parser.add_argument("--raw_root", required=True, help="extracted N-Cars folder (contains train/ and test/)")
    parser.add_argument("--out_root", required=True, help="where to create training/validation/testing")
    parser.add_argument("--split_file", default="splits/ncars_validation_files.txt")
    parser.add_argument("--val_fraction", type=float, default=0.1,
                        help="only used if --split_file does not exist yet")
    parser.add_argument("--seed", type=int, default=1, help="only used if --split_file does not exist yet")
    parser.add_argument("--report", default="", help="optional text file for the printed table")
    return parser.parse_args()


def list_split(root):
    """{class: sorted list of .npy file names} for one split folder."""
    return {c: sorted(f for f in os.listdir(os.path.join(root, c)) if f.endswith(".npy"))
            for c in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, c))}


def make_validation_split(train_files, fraction, seed):
    """Class-stratified random selection of `fraction` of the training files."""
    rng = np.random.RandomState(seed)
    selected = []
    for c, files in train_files.items():
        n_val = int(round(fraction * len(files)))
        chosen = rng.choice(len(files), size=n_val, replace=False)
        selected += [f"{c}/{files[i]}" for i in sorted(chosen)]
    return selected


def link_split(out_dir, raw_dir, files_per_class):
    for c, files in files_per_class.items():
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)
        for f in files:
            os.symlink(os.path.abspath(os.path.join(raw_dir, c, f)), os.path.join(out_dir, c, f))


if __name__ == "__main__":
    flags = FLAGS()
    train = list_split(os.path.join(flags.raw_root, "train"))
    test = list_split(os.path.join(flags.raw_root, "test"))
    assert sorted(train) == sorted(test), "train and test have different classes"

    # --- validation split: read the stored list, or create it once
    if os.path.isfile(flags.split_file):
        with open(flags.split_file) as f:
            val_list = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        print(f"Using the stored validation split {flags.split_file}")
    else:
        val_list = make_validation_split(train, flags.val_fraction, flags.seed)
        os.makedirs(os.path.dirname(os.path.abspath(flags.split_file)), exist_ok=True)
        with open(flags.split_file, "w") as f:
            f.write(f"# N-Cars validation split: {flags.val_fraction:.0%} of train/, stratified "
                    f"per class, numpy RandomState({flags.seed}) over sorted file names\n")
            f.write("\n".join(val_list) + "\n")
        print(f"Created validation split {flags.split_file}")

    val_set = set(val_list)
    all_train = {f"{c}/{f}" for c, files in train.items() for f in files}
    missing = val_set - all_train
    assert not missing, f"{len(missing)} validation files not found in train/, e.g. {sorted(missing)[:3]}"

    training = {c: [f for f in files if f"{c}/{f}" not in val_set] for c, files in train.items()}
    validation = {c: [f for f in files if f"{c}/{f}" in val_set] for c, files in train.items()}

    # --- build the symlink folders (re-created from scratch every time)
    if os.path.isdir(flags.out_root):
        assert os.path.isfile(os.path.join(flags.out_root, MARKER)), \
            f"{flags.out_root} exists but was not created by this script; refusing to delete it"
        shutil.rmtree(flags.out_root)
    os.makedirs(flags.out_root)
    open(os.path.join(flags.out_root, MARKER), "w").close()
    link_split(os.path.join(flags.out_root, "training"), os.path.join(flags.raw_root, "train"), training)
    link_split(os.path.join(flags.out_root, "validation"), os.path.join(flags.raw_root, "train"), validation)
    link_split(os.path.join(flags.out_root, "testing"), os.path.join(flags.raw_root, "test"), test)

    # --- print the split sizes
    classes = sorted(train)
    rows = [("original train/", train), ("original test/", test),
            ("training (used)", training), ("validation (used)", validation), ("testing (used)", test)]
    header = f"{'split':<20}" + "".join(f"{c:>12}" for c in classes) + f"{'total':>10}"
    lines = ["N-Cars split sizes (number of samples)", header, "-" * len(header)]
    for name, split in rows:
        counts = [len(split[c]) for c in classes]
        lines.append(f"{name:<20}" + "".join(f"{n:>12}" for n in counts) + f"{sum(counts):>10}")
        if name == "original test/":
            lines.append("-" * len(header))
    lines.append(f"\nValidation = {len(val_list)} files held out from original train/ "
                 f"(list: {flags.split_file}); the test split is unchanged.")
    report = "\n".join(lines)
    print(report)
    if flags.report:
        os.makedirs(os.path.dirname(os.path.abspath(flags.report)), exist_ok=True)
        with open(flags.report, "w") as f:
            f.write(report + "\n")
