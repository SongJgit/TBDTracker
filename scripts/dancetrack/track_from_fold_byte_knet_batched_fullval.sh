#!/bin/bash
# Full DanceTrack val (25 seqs / 25508 frames) FPS benchmark for the batched
# motion model, run strictly one weight at a time.
#
# Same command line as track_from_fold_byte_knet_testscripts.sh, with the
# single-sequence data cfg swapped for the whole val split:
#   DATASET_CFG dancetrack-test_scripts -> dancetrack-val
#   EVAL_YAML   DanceTrack-test_scripts  -> DanceTrack
#
# Per-sequence FPS is only emitted on stderr by track.py, so every run is logged
# to logs/fullval_batched/<name>.log and kept.

DATASET_CFG="dancetrack-val"
TRACKER_CFG="bytetrack"
EVAL_YAML="DanceTrack"
MOTION_MODEL_TYPE="${MOTION_MODEL_TYPE:-knet_batched}"
MOTION_MODEL_DEVICE="${MOTION_MODEL_DEVICE:-cpu}"
# Set PY when running detached (nohup) so the conda env is used without activation.
PY="${PY:-python}"

RUNS_ROOT=/data/Project/FIlters/filternet-dev/runs
cd "$(dirname "$0")/../.." || exit 1
LOG_DIR=logs/fullval_batched
mkdir -p "$LOG_DIR"

declare -a NAMES=(
"BatchKNet-KNet-001-98496-WH"
"BatchKNet-SKNet-001-98280-WH"
"BatchKNet-SIKNet-001-97952-WH"
"BatchKNet-PKNet-002-93004-WH"
"BatchKNet-PKNetHD32-002-92936-WH"
"BatchKNet-MoDEPKNet-001-98727-WH"
"BatchKNet-MoDEPKNetGHD32-0001-99880-WH"
)

declare -a PATHS=(
"$RUNS_ROOT/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98496.ckpt"
"$RUNS_ROOT/Dance_msl50_0.01_NBWH_CXCYWH/SK_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98280.ckpt"
"$RUNS_ROOT/Dance_msl50_0.01_NBWH_CXCYWH/SIK_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.97952.ckpt"
"$RUNS_ROOT/Dance_msl50_0.02_CXCYWH_test/PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=4-valAR=0.93004.ckpt"
"$RUNS_ROOT/Dance_msl50_0.02_CXCYWH_test/PKNet_mem5_hd32_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/checkpoints/epoch=9-valAR=0.92936.ckpt"
"$RUNS_ROOT/Dance_msl50_0.01_NBWH_CXCYWH/VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98727.ckpt"
"$RUNS_ROOT/Dance_msl50_0.001_CXCYWH_test/VSMMoDEPKNet_hd32_mem8_ghd32_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.99880.ckpt"
)

if [ ${#NAMES[@]} -ne ${#PATHS[@]} ]; then
    echo "Error: Length of NAMES and PATHS is not equal"
    exit 1
fi

for ((i=0; i<${#NAMES[@]}; i++)); do
    SAVE_FOLDER="${NAMES[i]}"
    MOTION_MODEL_PATH="${PATHS[i]}"
    # The names in NAMES are batched-side; keep a per-track rerun from overwriting them.
    if [ "$MOTION_MODEL_TYPE" != "knet_batched" ]; then
        SAVE_FOLDER="${SAVE_FOLDER}-${MOTION_MODEL_TYPE}"
    fi
    LOG_FILE="$LOG_DIR/${SAVE_FOLDER}.log"

    echo "====================================="
    echo "Current $i / ${#NAMES[@]}"
    echo "SAVE_FOLDER: $SAVE_FOLDER"
    echo "MOTION_MODEL_PATH: $MOTION_MODEL_PATH"
    echo "START $(date +%FT%T)"
    echo "====================================="

    "$PY" track.py \
        --dataset "$DATASET_CFG" \
        --tracker "$TRACKER_CFG" \
        --cfg_options tracker.motion_format=knet \
        --motion_model_path "$MOTION_MODEL_PATH" \
        --motion_model_type "$MOTION_MODEL_TYPE" \
        --motion_model_device "$MOTION_MODEL_DEVICE" \
        --eval_yaml "$EVAL_YAML" \
        --save_folder "$SAVE_FOLDER" \
        file > "$LOG_FILE" 2>&1

    if [ $? -ne 0 ]; then
        echo "Error: $i $SAVE_FOLDER (see $LOG_FILE)"
    else
        echo "OK $i $SAVE_FOLDER avg_fps=$(grep -oP "average fps: \K[0-9.]+" "$LOG_FILE") END $(date +%FT%T)"
    fi
done

echo "ALLDONE $(date +%FT%T)"
