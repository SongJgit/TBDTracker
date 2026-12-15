#!/bin/bash

DATASET_CFG="bisai"
TRACKER_CFG="bytetrack"
EVAL_YAML="AntiUAV"
DETECTED_FOLDER="./results_detected/bisai/val"
MIN_AREA=0.5
CFG_OPTIONS_PLUS_ARRAY=("tracker.track_thresh_low=0.05" "tracker.init_thresh=0.05" "tracker.track_buffer=60" "tracker.track_thresh_high=0.8")

SAVE_FOLDER="fromdet-KF-val"


# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER_CFG" \
    --min_area "$MIN_AREA" \
    --cfg_options "${CFG_OPTIONS_PLUS_ARRAY[@]}" \
    --eval_yaml "$EVAL_YAML" \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
