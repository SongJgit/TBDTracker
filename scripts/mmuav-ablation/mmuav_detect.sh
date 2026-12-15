#!/bin/bash

# Define parameters as uppercase variables
# DATASET="MMUAV-test"
DATASET="MMUAV-ablation"
DETECTOR="yolo26"
WEIGHTS="./weights/detector_weighs/detect_weight/detect/UAV-V2/yolo26m-im640-bs32-100e-2*4090/weights/best.pt"
SAVE_IMAGES="--save_images"

IMG_SIZE=640


# Run detection script
python detect.py \
    --dataset ${DATASET} \
    --detector ${DETECTOR} \
    --img_size ${IMG_SIZE} \
    --weights ${WEIGHTS} \
    ${SAVE_IMAGES} \
