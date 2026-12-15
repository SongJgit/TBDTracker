#!/bin/bash

# Define parameters as uppercase variables
DATASET="dancetrack-val"
DETECTOR="yolo11"
WEIGHTS="/data/Project/MOT_Methods/boxmot/yolo11n.pt"

SAVE_IMAGES="--save_images"


# Run detection script
python detect.py \
    --dataset ${DATASET} \
    --detector ${DETECTOR} \
    --weights ${WEIGHTS} \
    ${SAVE_IMAGES} \
