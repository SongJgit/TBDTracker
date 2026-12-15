#!/bin/bash

DATASET_CFG="dancetrack-val"
TRACKER="botsort"
motion_format="botknet"
MIN_AREA=150
CONF_THRESH_LOW=0.1
CONF_THRESH=0.6
TRACK_BUFFER=30
INIT_TRACK_THRESH=0.7
MATCH_THRESH=0.8
# SAVE_FOLDER="fromdet-KF"
MOTION_MODEL_PATH="/home/feng/songj_workspace/filternet-dev/runs/Dance_msl50_GT_CXCYWH/SIK_sNone_dNone_wd0.001_lr0.001_v1/checkpoints/epoch=19-valAR=0.86198.ckpt"
SAVE_FOLDER="fromdet-SIK-GT-0.86198"
DETECTED_FOLDER="./results_detected/dance/val"

# 执行跟踪命令
python track.py \
    --dataset "$DATASET_CFG" \
    --tracker "$TRACKER" \
    --motion_format "$motion_format" \
    --motion_model_path "$MOTION_MODEL_PATH" \
    --min_area "$MIN_AREA" \
    --conf_thresh_low "$CONF_THRESH_LOW" \
    --conf_thresh "$CONF_THRESH" \
    --track_buffer "$TRACK_BUFFER" \
    --init_thresh "$INIT_TRACK_THRESH" \
    --match_thresh "$MATCH_THRESH" \
    --save_folder "$SAVE_FOLDER" \
    file \
    --detected_folder "$DETECTED_FOLDER"
