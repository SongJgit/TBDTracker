#!/bin/bash

# Define parameters as uppercase variables
DATASET="AntiUAV-val"
DETECTOR="yolo12"
WEIGHTS="./weights/detector_weighs/SongJ___4th-AntiUAV-MOT/4th-AntiUAV/yolo26l-im640-bs96-100e-4*40802/weights/best.pt"
SAVE_IMAGES="--save_images"
IMG_SIZE=640
SAVE_DIR="./results_detected/antiuav-half/"

# Run detection script
python detect.py \
    --dataset ${DATASET} \
    --detector ${DETECTOR} \
    --img_size ${IMG_SIZE} \
    --weights ${WEIGHTS} \
    ${SAVE_IMAGES} \
    --save_dir ${SAVE_DIR}
