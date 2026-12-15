#!/bin/bash

DATASET_CFG="dancetrack-val"
TRACKER_CFG="bytetrack"
EVAL_YAML="DanceTrack"


SAVE_FOLDER="fromdet-KF-test"


# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER_CFG" \
    --eval_yaml "$EVAL_YAML" \
    --save_folder "$SAVE_FOLDER" \
    file \

