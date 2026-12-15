#!/bin/bash

DATASET_CFG="./cfg/data_cfg/mot17-half-val.yaml"
TRACKER="bytetrack"
motion_format="byte"
MIN_AREA=150
CONF_THRESH_LOW=0.1
CONF_THRESH=0.6
TRACK_BUFFER=30
INIT_TRACK_THRESH=0.6
SAVE_DIR="./track_results/mot17-fromdet-byteKF"
DETECTED_FOLDER="./det_results/mot17-half-val/val"

# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER" \
    --motion_format "$motion_format" \
    --min_area "$MIN_AREA" \
    --conf_thresh_low "$CONF_THRESH_LOW" \
    --conf_thresh "$CONF_THRESH" \
    --track_buffer "$TRACK_BUFFER" \
    --init_thresh "$INIT_TRACK_THRESH" \
    --save_images \
    --save_dir "$SAVE_DIR" \
    file \
    --detected_folder "$DETECTED_FOLDER"
