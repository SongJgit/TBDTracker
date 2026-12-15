#!/bin/bash

DATASET_CFG="Semi-val"
TRACKER_CFG="bytetrack"
DETECTED_FOLDER="/data/Project/MOT_Methods/TBDTracker-dev/results_detected/Semi20260128/val"
EVAL_YAML="Semi-val"

SAVE_FOLDER="fromdet-KF"


# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER_CFG" \
    --eval_yaml "$EVAL_YAML" \
    --min_area 10 \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
