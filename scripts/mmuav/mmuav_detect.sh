#!/bin/bash

# Define parameters as uppercase variables
# DATASET="./configs/data_cfg/MMUAV-test.yaml"
DATASET="MMUAV-train"
DETECTOR="yolo26"
WEIGHTS="./weights/detector_weighs/detect_weight/detect/UAV-V2/yolo26m-im640-bs32-100e-2*4090/weights/best.pt"
SAVE_IMAGES="--save_images"

IMG_SIZE=640
SAVE_DIR="./results_detected/mmuav/"

# Run detection script
python detect.py \
    --dataset ${DATASET} \
    --detector ${DETECTOR} \
    --img_size ${IMG_SIZE} \
    --weights ${WEIGHTS} \
    ${SAVE_IMAGES} \
    --save_dir ${SAVE_DIR}
