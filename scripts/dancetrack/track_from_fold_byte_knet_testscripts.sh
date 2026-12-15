#!/bin/bash

DATASET_CFG="dancetrack-test_scripts"
TRACKER_CFG="bytetrack"
EVAL_YAML="DanceTrack-test_scripts"

CFG_OPTIONS="tracker.motion_format=knet"

# knet = one batch=1 forward per tracklet (historical behaviour, keeps the
# published numbers reproducible). knet_batched = shared dense state pool, one
# batched forward per phase. Override without editing this file:
#   MOTION_MODEL_TYPE=knet_batched bash ./scripts/dancetrack/track_from_fold_byte_knet_testscripts.sh
MOTION_MODEL_TYPE="${MOTION_MODEL_TYPE:-knet}"
MOTION_MODEL_DEVICE="${MOTION_MODEL_DEVICE:-cpu}"


declare -a MOTION_MODEL_PATHS=(
"/data/Project/FIlters/filternet-dev/runs/Dance_msl50_0.01_NBWH_CXCYWH/KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98496.ckpt"
)

declare -a SAVE_FOLDERS=(
"fromdet-TestCodeKNet-001-98496-WH-test"
)


if [ ${#SAVE_FOLDERS[@]} -ne ${#MOTION_MODEL_PATHS[@]} ]; then
    echo "Error: Length of SAVE_FOLDERS and MOTION_MODEL_PATHS is not equal"
    exit 1
fi

for ((i=0; i<${#SAVE_FOLDERS[@]}; i++)); do
    SAVE_FOLDER="${SAVE_FOLDERS[i]}"
    MOTION_MODEL_PATH="${MOTION_MODEL_PATHS[i]}"
    # Keep the two implementations side by side instead of overwriting.
    if [ "$MOTION_MODEL_TYPE" != "knet" ]; then
        SAVE_FOLDER="${SAVE_FOLDER}-${MOTION_MODEL_TYPE}"
    fi

    echo "====================================="
    echo "Current $i"
    echo "SAVE_FOLDER: $SAVE_FOLDER"
    echo "MOTION_MODEL_PATH: $MOTION_MODEL_PATH"
    echo "====================================="

    # 执行跟踪命令
    python track.py \
        --dataset "$DATASET_CFG" \
        --tracker "$TRACKER_CFG" \
        --cfg_options "$CFG_OPTIONS" \
        --motion_model_path "$MOTION_MODEL_PATH" \
        --motion_model_type "$MOTION_MODEL_TYPE" \
        --motion_model_device "$MOTION_MODEL_DEVICE" \
        --eval_yaml "$EVAL_YAML" \
        --save_folder "$SAVE_FOLDER" \
        file \

    if [ $? -ne 0 ]; then
        echo "❌ Error: $i $SAVE_FOLDER"
        # 可选：失败后退出（注释则继续）
        # exit 1
    else
        echo "✅ $i Successfully:$SAVE_FOLDER"
    fi
done

echo "All done"
