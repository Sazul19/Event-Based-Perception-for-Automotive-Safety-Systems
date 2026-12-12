#!/usr/bin/env bash
# Run the whole experiment: histogram vs. voxel grid vs. EST on N-Cars, same ResNet-34,
# same seed / epochs / batch size / optimiser / learning rate.
#
#   bash run_all.sh            # full experiment  -> runs/full/,   results/
#   bash run_all.sh --sanity   # 2-epoch check    -> runs/sanity/, results_sanity/
#
# Re-running continues where it stopped: finished steps are skipped, and an interrupted
# training run resumes from its last completed epoch (runs/<mode>/<rep>/last.pth).
#
# Optional environment variables:
#   DATA_DIR     where N-Cars is downloaded / extracted   (default: ../data)
#   RUNS_ROOT    where checkpoints and logs are written    (default: runs)
#   DEVICE       (default: cuda:0)      NUM_WORKERS (default: 2, Colab has 2 CPU cores)
set -uo pipefail
cd "$(dirname "$0")"

MODE="full"
if [[ "${1:-}" == "--sanity" ]]; then MODE="sanity"; fi

# ---------------- shared hyper-parameters (identical for all representations) -----------
SEED=1
BATCH_SIZE=4          # upstream default
LR=1e-4               # upstream default (Adam), halved every 10 epochs
NUM_BINS=9            # time bins for voxel grid and EST
SENSOR_HEIGHT=100     # N-Cars resolution
SENSOR_WIDTH=120
if [[ "$MODE" == "sanity" ]]; then NUM_EPOCHS=2; RESULTS_DIR=results_sanity
else NUM_EPOCHS=30; RESULTS_DIR=results; fi   # 30 = upstream default
REPRESENTATIONS="histogram voxel est"

DATA_DIR="${DATA_DIR:-../data}"
RUNS_DIR="${RUNS_ROOT:-runs}/$MODE"
DEVICE="${DEVICE:-cuda:0}"
NUM_WORKERS="${NUM_WORKERS:-2}"

ZIP_URL="http://rpg.ifi.uzh.ch/datasets/gehrig_et_al_iccv19/N-Cars.zip"
ZIP_SHA256="c4176b2d1d832ab1b9c8245175aadd7d44289ec95e3a231627898e189dd950bf"
SPLIT_DIR="$DATA_DIR/N-Cars-split"

echo "=== mode: $MODE | epochs: $NUM_EPOCHS | runs: $RUNS_DIR | results: $RESULTS_DIR"

# ---------------- 1. data ----------------------------------------------------------------
mkdir -p "$DATA_DIR" "$RUNS_DIR" "$RESULTS_DIR"
if [[ ! -d "$DATA_DIR/N-Cars/train" ]]; then
    if [[ ! -f "$DATA_DIR/N-Cars.zip" ]]; then
        echo "=== downloading N-Cars (594 MB)"
        curl -L --retry 3 -o "$DATA_DIR/N-Cars.zip" "$ZIP_URL" || exit 1
    fi
    echo "$ZIP_SHA256  $DATA_DIR/N-Cars.zip" | sha256sum -c - || { echo "checksum mismatch"; exit 1; }
    unzip -q "$DATA_DIR/N-Cars.zip" -d "$DATA_DIR" || exit 1
fi

# ---------------- 2. splits (prints the split sizes) --------------------------------------
python prepare_ncars.py --raw_root "$DATA_DIR/N-Cars" --out_root "$SPLIT_DIR" \
    --split_file splits/ncars_validation_files.txt --report "$RESULTS_DIR/dataset_splits.txt" || exit 1

# ---------------- 3. train, test, benchmark each representation ---------------------------
for REP in $REPRESENTATIONS; do
    LOG_DIR="$RUNS_DIR/$REP"
    mkdir -p "$LOG_DIR"
    echo "=== [$REP] training"
    if grep -qs '"status": "completed"' "$LOG_DIR/train_summary.json"; then
        echo "    already completed, skipping"
    else
        python main.py \
            --representation "$REP" \
            --training_dataset "$SPLIT_DIR/training" \
            --validation_dataset "$SPLIT_DIR/validation" \
            --log_dir "$LOG_DIR" \
            --device "$DEVICE" --num_workers "$NUM_WORKERS" \
            --seed "$SEED" --batch_size "$BATCH_SIZE" --lr "$LR" --num_epochs "$NUM_EPOCHS" \
            --num_bins "$NUM_BINS" --sensor_height "$SENSOR_HEIGHT" --sensor_width "$SENSOR_WIDTH" \
            --save_every_n_epochs 0 --resume true 2>&1 | tee -a "$LOG_DIR/train.log"
        if [[ ${PIPESTATUS[0]} -ne 0 ]]; then
            echo "!!! [$REP] training failed (see $LOG_DIR/train.log); continuing with the next one"
            continue
        fi
    fi

    echo "=== [$REP] test accuracy (best-validation checkpoint)"
    if [[ ! -f "$LOG_DIR/test.json" ]]; then
        python testing.py --checkpoint "$LOG_DIR/model_best.pth" --test_dataset "$SPLIT_DIR/testing" \
            --device "$DEVICE" --num_workers "$NUM_WORKERS" --batch_size "$BATCH_SIZE" \
            --output "$LOG_DIR/test.json" 2>&1 | tee "$LOG_DIR/test.log"
    fi

    echo "=== [$REP] latency benchmark"
    if [[ ! -f "$LOG_DIR/benchmark.json" ]]; then
        python benchmark.py --checkpoint "$LOG_DIR/model_best.pth" --test_dataset "$SPLIT_DIR/testing" \
            --device "$DEVICE" --num_workers "$NUM_WORKERS" --warmup 50 \
            --output "$LOG_DIR/benchmark.json" 2>&1 | tee "$LOG_DIR/benchmark.log"
    fi
done

# ---------------- 4. tables, plots, README ------------------------------------------------
NOTE=""
if [[ "$MODE" == "sanity" ]]; then
    NOTE="SANITY CHECK ONLY: ${NUM_EPOCHS} epochs per representation. These are not the final results."
fi
python summarize_results.py --runs_dir "$RUNS_DIR" --results_dir "$RESULTS_DIR" --note "$NOTE"
