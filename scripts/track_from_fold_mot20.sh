#!/bin/bash

DATASET_CFG="mot20-half-val"
TRACKER="bytetrack"
motion_format="byteknet"
MIN_AREA=150
CONF_THRESH_LOW=0.1
CONF_THRESH=0.6
TRACK_BUFFER=30
INIT_TRACK_THRESH=0.6
MOTION_MODEL_PATH="/data/Project/FIlters/filternet-dev/runs/MOT20_msl50_0.1_CXCYWH/KNetArch2_sNone_dNone_wd0.0001_lr0.0001_v0"
SAVE_FOLDER="fromdet_KNetArch2"
DETECTED_FOLDER="./results_detected/mot20-half/val"

# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER" \
    --motion_format "$motion_format" \
    --min_area "$MIN_AREA" \
    --motion_model_path "$MOTION_MODEL_PATH" \
    --conf_thresh_low "$CONF_THRESH_LOW" \
    --conf_thresh "$CONF_THRESH" \
    --track_buffer "$TRACK_BUFFER" \
    --init_thresh "$INIT_TRACK_THRESH" \
    --save_images \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
