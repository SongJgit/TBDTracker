#!/bin/bash

DATASET_CFG="TrackDrone-train"
TRACKER_CFG="bytetrack"
DETECTED_FOLDER="/data/VisDroneMOT/VisDroneTrack/train"
EVAL_YAML="TrackDrone-train"

SAVE_FOLDER="fromdet-KF"


# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER_CFG" \
    --eval_yaml "$EVAL_YAML" \
    --min_area 10 \
    --save_videos \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
