#!/bin/bash

# Define parameters as uppercase variables
DATASET="Semi-val"
DETECTOR="yolo11"
WEIGHTS="/data/Project/MOT_Methods/TBDTracker-dev/weights/detector_weighs/yolo11n-best.pt"
SAVE_IMAGES="--save_images"
IMG_SIZE=1280
SAVE_DIR="./results_detected/Semi20260128/"

# Run detection script
python detect.py \
    --dataset ${DATASET} \
    --detector ${DETECTOR} \
    --img_size ${IMG_SIZE} \
    --weights ${WEIGHTS} \
    ${SAVE_IMAGES} \
    --save_dir ${SAVE_DIR}
